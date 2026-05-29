# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future, TimeoutError
from typing import Any, List, Optional, Sequence, Set
import asyncio
import struct
import threading
import time

# Third Party
import torch
import numpy as np

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.observability import LMCStatsMonitor, PrometheusLogger
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.storage_backend.abstract_backend import StorageBackendInterface
from lmcache.v1.storage_backend.connector import CreateConnector
from lmcache.v1.storage_backend.connector.base_connector import RemoteConnector
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.naive_serde import CreateSerde

logger = init_logger(__name__)


class RemoteBackend(StorageBackendInterface):
    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        loop: asyncio.AbstractEventLoop,
        local_cpu_backend: LocalCPUBackend,
        dst_device: str = "cuda",
    ):
        super().__init__(dst_device=dst_device)
        self.put_tasks: Set[CacheEngineKey] = set()
        self.lock = threading.Lock()

        assert config.remote_url is not None

        self.remote_url = config.remote_url
        self.blocking_timeout_secs = config.blocking_timeout_secs

        self.local_cpu_backend = local_cpu_backend

        self.loop = loop
        self.config = config
        self.metadata = metadata

        # Re-establish connection only when the connection
        # has been lost for 10 secs
        self.connection: Optional[RemoteConnector] = None
        self.min_reconnect_interval = 10
        self.failure_time = -1000000.0
        self.init_connection()

        assert config.remote_serde is not None
        self.serializer, self.deserializer = CreateSerde(
            config.remote_serde, metadata, config
        )

        # Precompute MLA mode status
        self._mla_worker_id_as0_mode = (
            config.get_extra_config_value(
                "remote_enable_mla_worker_id_as0", metadata.use_mla
            )
            and metadata.use_mla
            and metadata.world_size > 1
            and metadata.worker_id != 0
        )
        logger.info(f"metadata={metadata}")
        logger.info(
            f"Connected to remote storage at {config.remote_url}, "
            f"remote_mla_worker_id_as_0 mode: {self._mla_worker_id_as0_mode}"
        )

        # TODO(Jiayi): If we want to have cache admission policies,
        # we must make decision (whether to send or not) at the local side

        self.stats_monitor = LMCStatsMonitor.GetOrCreate()

        # Create RemoteMonitor instance, which initializes the
        # connection status and active connector dynamically
        # First Party
        from lmcache.v1.storage_backend.remote_monitor import RemoteMonitor

        self.remote_monitor = RemoteMonitor(self)

        # Start the remote monitor thread (if ping is supported)
        self.remote_monitor.start()

        self._setup_metrics()

    def _setup_metrics(self):
        prometheus_logger = PrometheusLogger.GetInstanceOrNone()
        if prometheus_logger is not None:
            prometheus_logger.remote_put_task_num.set_function(
                lambda: len(self.put_tasks)
            )

    def __str__(self):
        return self.__class__.__name__

    def init_connection(self):
        # Initialize connection
        if self.connection is not None:
            return
        if (time.time() - self.failure_time) < self.min_reconnect_interval:
            logger.warning(
                "Connection will not be re-established yet "
                "since it has not been long enough since "
                "the last failure"
            )
            return
        try:
            assert self.config.remote_url is not None
            self.connection = CreateConnector(
                self.config.remote_url,
                self.loop,
                self.local_cpu_backend,
                self.config,
                self.metadata,
            )
            logger.info(
                f"Connection initialized/re-established at {self.config.remote_url}"
            )
        except Exception as e:
            with self.lock:
                self.failure_time = time.time()
            logger.warning(f"Failed to initialize/re-establish remote connection: {e}")
            self.connection = None

    def contains(self, key: CacheEngineKey, pin: bool = False) -> bool:
        if self.connection is None:
            logger.warning("Connection is None in contains, returning False")
            return False

        if self.config.remote_serde == "kvcodec" and hasattr(key, "layer_id"):
            key = CacheEngineKey(
                key.fmt,
                key.model_name,
                key.world_size,
                key.worker_id,
                key.chunk_hash,
                key.request_configs,
            )

        # For MLA worker id as 0 mode, use worker_id 0
        if self._mla_worker_id_as0_mode:
            key = CacheEngineKey(
                key.fmt,
                key.model_name,
                key.world_size,
                0,
                key.chunk_hash,
                key.request_configs,
            )

        try:
            if self.config.extra_config is not None and self.config.extra_config.get(
                "use_exists_sync", False
            ):
                logger.info(f"Using exists_sync for key: {key}")
                return self.connection.exists_sync(key)
            else:
                logger.info(f"Using exists for key: {key}")
                future = asyncio.run_coroutine_threadsafe(
                    self.connection.exists(key), self.loop
                )
                res = future.result()
                return res
        except Exception as e:
            logger.warning(f"Remote connection failed in contains: {e}")
            logger.warning("Returning False")
            return False

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        with self.lock:
            return key in self.put_tasks

    def put_callback(self, future: Future, key: CacheEngineKey):
        """
        Callback function for put tasks.
        """
        with self.lock:
            self.put_tasks.discard(key)

    def submit_put_task(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
    ) -> Future:
        def create_immediate_empty_future() -> Future:
            f: Future = Future()
            f.set_result(None)
            return f

        if self.connection is None:
            logger.warning("Connection is None in submit_put_task, returning None")
            return create_immediate_empty_future()

        # If MLA worker id as 0 mode is enabled, skip put tasks
        if self._mla_worker_id_as0_mode:
            return create_immediate_empty_future()

        if self.exists_in_put_tasks(key):
            return create_immediate_empty_future()

        memory_obj.ref_count_up()

        with self.lock:
            self.put_tasks.add(key)

        compressed_memory_obj = self.serializer.serialize(memory_obj)
        memory_obj.ref_count_down()

        # NOTE: No need to do error handling here
        # since the `future` is never waited
        # logger.info(f"Submitting put task for key: {key}, compressed_memory_obj length: {len(compressed_memory_obj)}")
        future = asyncio.run_coroutine_threadsafe(
            self.connection.put(key, compressed_memory_obj), self.loop
        )
        lambda_callback = lambda f: self.put_callback(f, key)
        future.add_done_callback(lambda_callback)
        return future

    def batched_put_callback(self, future: Future, keys: List[CacheEngineKey]):
        """
        Callback function for batched put tasks.
        """
        with self.lock:
            self.put_tasks.difference_update(keys)

    def batched_submit_put_task(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec: Any = None,
    ) -> None:
        if self.connection is None:
            logger.warning(
                "Connection is None in batched_submit_put_task, returning None"
            )
            return
        if self.connection.support_batched_put():
            if self._mla_worker_id_as0_mode:
                return

            compressed_memory_objs = []

            for memory_obj in memory_objs:
                memory_obj.ref_count_up()
                compressed_memory_objs.append(self.serializer.serialize(memory_obj))
                memory_obj.ref_count_down()

            future = asyncio.run_coroutine_threadsafe(
                self.connection.batched_put(keys, compressed_memory_objs),  # type: ignore
                self.loop,
            )
            lambda_callback = lambda f: self.batched_put_callback(f, keys)  # type: ignore
            future.add_done_callback(lambda_callback)
        else:
            for key, memory_obj in zip(keys, memory_objs, strict=False):
                self.submit_put_task(key, memory_obj)

    @_lmcache_nvtx_annotate
    def get_blocking(
        self,
        key: CacheEngineKey,
    ) -> Optional[MemoryObj]:
        """
        Blocking get function.
        """

        if self.connection is None:
            logger.warning("Connection is None in get_blocking, returning None")
            return None
        # For MLA worker id as 0 mode, use worker_id 0
        if self._mla_worker_id_as0_mode:
            key = CacheEngineKey(
                key.fmt,
                key.model_name,
                key.world_size,
                0,
                key.chunk_hash,
                key.request_configs,
            )
        t1 = time.perf_counter()
        future = asyncio.run_coroutine_threadsafe(self.connection.get(key), self.loop)

        try:
            memory_obj = future.result(self.blocking_timeout_secs)
        except Exception as e:
            if isinstance(e, TimeoutError):
                logger.warning("get blocking timeout, trigger cancel the future task")
                future.cancel()
            logger.warning(f"Error occurred in get_blocking: {e}")
            logger.warning("Returning None")
            return None

        t2 = time.perf_counter()
        self.stats_monitor.update_interval_remote_time_to_get_sync((t2 - t1) * 1000)
        if memory_obj is None:
            return None
        decompressed_memory_obj = self.deserializer.deserialize(memory_obj)
        t3 = time.perf_counter()
        logger.debug(
            f"Get takes {(t2 - t1) * 1000:.6f} msec, "
            f"deserialization takes {(t3 - t2) * 1000:.6f} msec"
        )
        return decompressed_memory_obj

    def batched_get_blocking(
        self,
        keys: List[CacheEngineKey],
        gpu_connector=None,
        starts: Optional[List[int]] = None,
        ends: Optional[List[int]] = None,
        **kwargs
    ) -> List[Optional[MemoryObj]]:
        logger.info("batched_get_blocking")
        if self.connection is None:
            logger.warning("Connection is None in batched_get_blocking, returning None")
            return [None] * len(keys)

        # For MLA worker id as 0 mode, use worker_id 0
        if self._mla_worker_id_as0_mode:
            new_keys = [
                CacheEngineKey(
                    key.fmt,
                    key.model_name,
                    key.world_size,
                    0,
                    key.chunk_hash,
                    key.request_configs,
                )
                for key in keys
            ]
        else:
            new_keys = keys

        t1 = time.perf_counter()
        # batched get
        if self.connection.support_batched_get():
            future = asyncio.run_coroutine_threadsafe(
                self.connection.batched_get(new_keys), self.loop
            )
            try:
                memory_objs = future.result(self.blocking_timeout_secs)
            except Exception as e:
                if isinstance(e, TimeoutError):
                    logger.warning(
                        "batched get blocking timeout, trigger cancel the future task"
                    )
                    future.cancel()
                with self.lock:
                    self.connection = None
                    self.failure_time = time.time()
                logger.warning(
                    f"Error occurred in batched_get_blocking: {e}, returning None list"
                )
                return [None] * len(keys)
        else:
            futures = [
                asyncio.run_coroutine_threadsafe(self.connection.get(key), self.loop)
                for key in new_keys
            ]
            memory_objs = []
            failed = False
            for fut in futures:
                if not failed:
                    try:
                        memory_obj = fut.result(self.blocking_timeout_secs)
                    except Exception as e:
                        failed = True
                        if isinstance(e, TimeoutError):
                            logger.warning(
                                "get blocking timeout, trigger cancel the future task"
                            )
                            fut.cancel()
                        with self.lock:
                            self.connection = None
                            self.failure_time = time.time()
                        logger.warning(
                            f"Error occurred in get_blocking: {e}, returning None"
                        )
                        memory_obj = None
                    memory_objs.append(memory_obj)
                else:
                    memory_objs.append(None)
                    fut.cancel()

        t2 = time.perf_counter()
        self.stats_monitor.update_interval_remote_time_to_get_sync((t2 - t1) * 1000)
        decompressed_memory_objs: list[Optional[MemoryObj]] = []
        
        # Liang: 获取transferred_sizes列表用于统计
        transferred_sizes = kwargs.get('transferred_sizes', None)
        
        # Liang: 每次deserialize完成后立即传输到GPU，减少显存占用峰值
        for idx, memory_obj in enumerate(memory_objs):
            if memory_obj is None:
                decompressed_memory_objs.append(None)
            else:
                decompressed_obj = self.deserializer.deserialize(memory_obj)
                
                # 立即传输到GPU，传输后立即释放对象引用以减少显存占用
                if gpu_connector is not None and starts is not None and ends is not None:
                    try:
                        # 先获取size信息用于统计
                        obj_size = decompressed_obj.get_size()
                        # 立即传输到GPU
                        gpu_connector.to_gpu(decompressed_obj, starts[idx], ends[idx], **kwargs)
                        # 记录已传输对象的大小
                        if transferred_sizes is not None:
                            transferred_sizes.append(obj_size)
                        # 传输到GPU后立即减少引用计数，让对象被释放
                        decompressed_obj.ref_count_down()
                        # 返回None，不再保留对象引用
                        decompressed_memory_objs.append(None)
                    except Exception as ex:
                        logger.warning(f"Failed to transfer to GPU: {ex}")
                        # 传输失败时仍保留对象引用
                        decompressed_memory_objs.append(decompressed_obj)
                else:
                    # 没有立即传输到GPU时保留对象引用
                    decompressed_memory_objs.append(decompressed_obj)
                
        t3 = time.perf_counter()
        logger.info(
            f"Batched get takes {(t2 - t1) * 1000:.6f} msec, "
            f"deserialization takes {(t3 - t2) * 1000:.6f} msec"
        )

        assert len(decompressed_memory_objs) == len(keys), (
            f"keys length: {len(keys)}, "
            f"decompressed memory objs length: {len(decompressed_memory_objs)}"
        )
        return decompressed_memory_objs

    # Liang: 添加批量获取序列化数据，用于kvcodec的异步layerwise加载
    def batched_get_serialized_layer(
        self,
        key: CacheEngineKey,
        layer_idx: int,
    ) -> List[Optional[MemoryObj]]:
        """Get serialized memory objects without deserializing them.
        
        This is useful for kvcodec where we want to deserialize layer by layer.
        
        Returns:
            List of BytesBufferMemoryObj (serialized data), not deserialized.
        """
        if self.connection is None:
            logger.warning("Connection is None in batched_get_serialized, returning None")
            return None

        # For MLA worker id as 0 mode, use worker_id 0
        if self._mla_worker_id_as0_mode:
            new_key = CacheEngineKey(
                key.fmt,
                key.model_name,
                key.world_size,
                0,
                key.chunk_hash,
                key.request_configs,
            )
        else:
            new_key = key
        t1 = time.perf_counter()
        future = asyncio.run_coroutine_threadsafe(self.connection.get(new_key, layer_idx), self.loop)
        try:
            memory_obj = future.result(self.blocking_timeout_secs)
        except Exception as e:
            if isinstance(e, TimeoutError):
                logger.warning(
                    "get serialized layer timeout, trigger cancel the future task"
                )
                future.cancel()
            with self.lock:
                self.connection = None
                self.failure_time = time.time()
            logger.warning(
                f"Error occurred in batched_get_serialized_layer: {e}, returning None"
            )
            return None
        t2 = time.perf_counter()
        get_ms = (t2 - t1) * 1000
        self.stats_monitor.update_interval_remote_time_to_get_sync(get_ms)
        if memory_obj is None:
            return None
        logger.info(
            f"[KV_BENCH] serialized_layer_get bytes={memory_obj.get_size()} "
            f"get_ms={get_ms:.3f} layer_idx={layer_idx} key={new_key}"
        )
        return memory_obj

    # Liang: 添加批量获取序列化数据，用于kvcodec的异步layerwise加载
    def batched_get_serialized(
        self,
        keys: List[CacheEngineKey],
    ) -> List[Optional[MemoryObj]]:
        """Get serialized memory objects without deserializing them.
        
        This is useful for kvcodec where we want to deserialize layer by layer.
        
        Returns:
            List of BytesBufferMemoryObj (serialized data), not deserialized.
        """
        if self.connection is None:
            logger.warning("Connection is None in batched_get_serialized, returning None")
            return [None] * len(keys)

        # For MLA worker id as 0 mode, use worker_id 0
        if self._mla_worker_id_as0_mode:
            new_keys = [
                CacheEngineKey(
                    key.fmt,
                    key.model_name,
                    key.world_size,
                    0,
                    key.chunk_hash,
                    key.request_configs,
                )
                for key in keys
            ]
        else:
            new_keys = keys

        t1 = time.perf_counter()
        # batched get
        if self.connection.support_batched_get():
            future = asyncio.run_coroutine_threadsafe(
                self.connection.batched_get(new_keys), self.loop
            )
            try:
                memory_objs = future.result(self.blocking_timeout_secs)
            except Exception as e:
                if isinstance(e, TimeoutError):
                    logger.warning(
                        "batched get serialized timeout, trigger cancel the future task"
                    )
                    future.cancel()
                with self.lock:
                    self.connection = None
                    self.failure_time = time.time()
                logger.warning(
                    f"Error occurred in batched_get_serialized: {e}, returning None list"
                )
                return [None] * len(keys)
        else:
            futures = [
                asyncio.run_coroutine_threadsafe(self.connection.get(key), self.loop)
                for key in new_keys
            ]
            memory_objs = []
            failed = False
            for fut in futures:
                if not failed:
                    try:
                        memory_obj = fut.result(self.blocking_timeout_secs)
                    except Exception as e:
                        failed = True
                        if isinstance(e, TimeoutError):
                            logger.warning("get timeout, cancel the future task")
                        fut.cancel()
                        with self.lock:
                            self.connection = None
                            self.failure_time = time.time()
                        logger.warning(f"Error occurred in get: {e}, setting connection to None")
                        memory_objs.append(None)
                    else:
                        memory_objs.append(memory_obj)
                else:
                    memory_objs.append(None)
                    fut.cancel()

        t2 = time.perf_counter()
        self.stats_monitor.update_interval_remote_time_to_get_sync((t2 - t1) * 1000)
        # TODO(jinghan): 保存传输时间数据到文件中以供后续计算不同带宽传输时间使用
        logger.info(f"Batched get serialized takes {(t2 - t1) * 1000:.6f} msec")
        # 保存传输时间到文件
        try:
            with open("/data/miliang/vllm-10.2/LMCache/examples/cachegen/bench_ttft.txt", "a") as f:
                f.write(f"Batched get serialized takes {(t2 - t1) * 1000:.6f} msec\n")
        except Exception as ex:
            logger.warning(f"Failed to write transfer time to file: {ex}")
        
        # Return serialized data WITHOUT deserializing
        return memory_objs

    async def support_batched_async_contains(self) -> bool:
        return (
            self.connection is not None
            and self.connection.support_batched_async_contains()
        )

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        if self.connection is None:
            logger.warning("Connection is None in batched_async_contains, returning 0")
            return 0
        if self._mla_worker_id_as0_mode:
            keys = [
                CacheEngineKey(
                    key.fmt,
                    key.model_name,
                    key.world_size,
                    0,
                    key.chunk_hash,
                    key.request_configs,
                )
                for key in keys
            ]

        try:
            assert self.connection.support_batched_async_contains(), (
                f"Connector {self.connection} does not support batched async contains"
            )
            return await self.connection.batched_async_contains(lookup_id, keys, pin)
        except Exception as e:
            logger.warning(f"Error occurred in batched_async_contains: {e}")
            return 0

    async def support_batched_get_non_blocking(self) -> bool:
        return (
            self.connection is not None
            and self.connection.support_batched_get_non_blocking()
        )

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: List[CacheEngineKey],
        transfer_spec: Any = None,
    ) -> List[MemoryObj]:
        if self.connection is None:
            logger.warning(
                "Connection is None in batched_get_non_blocking, returning empty list"
            )
            return []
        return await self.connection.batched_get_non_blocking(lookup_id, keys)

    def pin(self, key: CacheEngineKey) -> bool:
        logger.debug(
            "Remote backend does not support pin. "
            "This method is a no-op and will return True."
        )
        return True

    def unpin(self, key: CacheEngineKey) -> bool:
        logger.debug(
            "Remote backend does not support unpin. "
            "This method is a no-op and will return True."
        )
        return True

    def remove(self, key, force=True):
        if self.connection is None:
            logger.warning("Connection is None in remove, returning False")
            return False

        try:
            return self.connection.remove_sync(key)
        except Exception as e:
            logger.exception(
                f"Failed to remove key {key} from remote backend, error: {e}"
            )
            return False

    def get_allocator_backend(self):
        return self.local_cpu_backend

    def close(self):
        try:
            assert self.connection is not None
            future = asyncio.run_coroutine_threadsafe(
                self.connection.close(), self.loop
            )
            future.result()
            logger.info("Remote backend closed.")
        except Exception as e:
            logger.warning(f"Error occurred when closing remote connection: {e}")
