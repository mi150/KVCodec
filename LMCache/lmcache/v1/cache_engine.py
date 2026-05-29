# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import defaultdict
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
    Union,
)
import asyncio
import gc
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from lmcache.v1.multiprocess_decode import DecodeDispatcher

# Third Party
import torch

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.observability import LMCacheStatsLogger, LMCStatsMonitor
from lmcache.usage_context import InitializeUsageContext
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.event_manager import EventManager, EventType
from lmcache.v1.gpu_connector import (
    GPUConnectorInterface,
    SGLangLayerwiseGPUConnector,
    VLLMBufferLayerwiseGPUConnector,
    VLLMPagedMemLayerwiseGPUConnector,
)
from lmcache.v1.memory_management import CuFileMemoryAllocator  # noqa: E501
from lmcache.v1.memory_management import (  # noqa: E501
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    MixedMemoryAllocator,
    PagedTensorMemoryAllocator,
    TensorMemoryObj,
)
from lmcache.v1.storage_backend.storage_manager import StorageManager
from lmcache.v1.system_detection import NUMADetector, NUMAMapping
from lmcache.v1.token_database import (
    ChunkedTokenDatabase,
    SegmentTokenDatabase,
    TokenDatabase,
)

# Liang: 导入 TP group 用于跨 TP ranks 的同步
try:
    from vllm.distributed.parallel_state import (
        get_tp_group,
        get_tensor_model_parallel_world_size,
    )
    _HAS_TP_GROUP = True
except ImportError:
    _HAS_TP_GROUP = False
    logger_temp = init_logger(__name__)
    logger_temp.warning("Failed to import TP group utilities, TP synchronization will be disabled")

logger = init_logger(__name__)


class CacheEngineEndSignal:
    pass


class LMCacheEngine:
    """The main class for the cache engine.

    When storing the KV caches into the cache engine, it takes GPU KV
    caches from the serving engine and convert them into MemoryObjs that
    resides in the CPU. The MemoryObjs are then being stored into the
    StorageBackends in an asynchronous manner.

    When retrieving the KV caches from the cache engine, it fetches the
    MemoryObjs from the StorageBackends and convert them into GPU KV caches
    by GPUConnectors specialized for the serving engine.

    It also supports prefetching the KV caches from the StorageBackends.
    It relies on the StorageBackends to manage the requests of prefetching
    and real retrieval and avoid the conflicts.
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        token_database: TokenDatabase,
        gpu_connector: GPUConnectorInterface,
        broadcast_fn: Callable[[torch.Tensor, int], None],
        broadcast_object_fn: Callable[[Any, int], Any],
    ):
        logger.info(f"Creating LMCacheEngine with config: {config}")
        self.config = config
        self.metadata = metadata
        self.token_database = token_database
        self.gpu_connector = gpu_connector
        self.broadcast_fn = broadcast_fn
        self.broadcast_object_fn = broadcast_object_fn
        # save_only_first_rank only works when use mla
        self.save_only_first_rank = (
            self.config.get_extra_config_value("save_only_first_rank", metadata.use_mla)
            and metadata.use_mla
        )

        if self.save_only_first_rank:
            self.broadcast_stream = (
                self.gpu_connector.load_stream
                if hasattr(self.gpu_connector, "load_stream")
                else torch.cuda.Stream()
            )

        self.enable_controller = config.enable_controller

        # NOTE: Unix systems use fork by default
        multiprocessing.set_start_method("spawn", force=True)

        # avoid circular import
        # First Party
        from lmcache.v1.cache_controller import LMCacheWorker

        self.lmcache_worker: Optional[LMCacheWorker] = None
        if self.enable_controller:
            self.lmcache_worker = LMCacheWorker(config, metadata, self)

        self.async_loading = config.enable_async_loading
        self.event_manager = EventManager()

        self.storage_manager = StorageManager(
            config,
            metadata,
            # self.memory_allocator,
            event_manager=self.event_manager,
            lmcache_worker=self.lmcache_worker,
        )

        # HACK: remove this in the future
        # NOTE (Jiayi): This is currently used to support
        # dropping the kv cache from the buffer in PD backend
        # at decoder.
        self.remove_after_retrieve = config.enable_pd and config.pd_role == "receiver"

        self.use_layerwise = config.use_layerwise
        self.num_layers = metadata.kv_shape[0]
        if self.use_layerwise:
            if config.enable_blending:
                self.fmt = MemoryFormat.KV_2TD
            else:
                self.fmt = MemoryFormat.KV_T2D

        # NOTE(ApostaC): we haven't support lookup-cache yet
        self.lookup_cache: dict[CacheEngineKey, Any] = {}

        # lookup_id -> [pinned keys]
        self.lookup_pins: dict[str, list] = defaultdict(list)

        InitializeUsageContext(config.to_original_config(), metadata)
        self.stats_monitor = LMCStatsMonitor.GetOrCreate()

        self.post_inited = False

        # Whether to force store to wait if no CPU buffer is available
        self.force_store_wait = config.extra_config and config.extra_config.get(
            "force_store_wait", False
        )

        # Multi-process decode dispatcher (lazy init — needs CUDA context)
        self.kvcodec_num_workers = config.extra_config.get(
            "kvcodec_num_workers", 5
        ) if config.extra_config else 5
        self._decode_dispatcher: Optional[DecodeDispatcher] = None
        self.kvcodec_layerwise_workers = self._get_kvcodec_layerwise_workers()
        self._kvcodec_layerwise_executor: Optional[ThreadPoolExecutor] = None
        self._kvcodec_layerwise_executor_lock = threading.Lock()

        # Liang: 初始化serializer/deserializer缓存（仅在初始化时执行一次）
        # 优先使用RemoteBackend中已经创建好的serializer/deserializer，避免重复初始化
        self._serializer_cache = {}
        self._deserializer_cache = {}
        
        # 从RemoteBackend获取已创建的serializer/deserializer
        remote_backend = self.storage_manager.storage_backends.get("RemoteBackend")
        if remote_backend is not None and hasattr(remote_backend, 'deserializer'):
            # 直接使用RemoteBackend中已经创建的serializer/deserializer
            if self.config.remote_serde is not None:
                self._serializer_cache[self.config.remote_serde] = remote_backend.serializer
                self._deserializer_cache[self.config.remote_serde] = remote_backend.deserializer
                logger.info(f"Using serializer/deserializer from RemoteBackend for method: {self.config.remote_serde}")
        
        # 为了向后兼容，保留remote_deserializer属性
        self.remote_deserializer = self._deserializer_cache.get(self.config.remote_serde) if self.config.remote_serde else None

        gc.collect()
        if not config.py_enable_gc:
            gc.disable()

    @property
    def decode_dispatcher(self) -> DecodeDispatcher:
        if self._decode_dispatcher is None:
            gpu_id = self.gpu_connector.kvcaches[0].device.index
            self._decode_dispatcher = DecodeDispatcher(
                num_workers=self.kvcodec_num_workers,
                gpu_id=gpu_id,
            )
            logger.info(f"Lazy-initialized DecodeDispatcher with {self.kvcodec_num_workers} workers on GPU {gpu_id}")
        return self._decode_dispatcher

    def _get_serializer(self, method: str):
        """获取指定method的serializer，如果不存在则创建并缓存"""
        if method not in self._serializer_cache:
            from lmcache.v1.storage_backend.naive_serde import CreateSerde
            serializer, _ = CreateSerde(method, self.metadata, self.config)
            self._serializer_cache[method] = serializer
            logger.info(f"Created and cached serializer for method: {method}")
        return self._serializer_cache[method]
    
    def _get_deserializer(self, method: str):
        """获取指定method的deserializer，如果不存在则创建并缓存"""
        if method not in self._deserializer_cache:
            from lmcache.v1.storage_backend.naive_serde import CreateSerde
            _, deserializer = CreateSerde(method, self.metadata, self.config)
            self._deserializer_cache[method] = deserializer
            logger.info(f"Created and cached deserializer for method: {method}")
        return self._deserializer_cache[method]

    def _get_kvcodec_layerwise_workers(self) -> int:
        env_value = os.environ.get("KV_CODEC_LAYERWISE_WORKERS")
        raw_value = env_value
        if raw_value is None and self.config.extra_config:
            raw_value = self.config.extra_config.get("kvcodec_layerwise_workers", 1)
        if raw_value is None:
            return 1
        try:
            workers = int(raw_value)
        except (TypeError, ValueError):
            logger.warning(
                "Invalid kvcodec layerwise worker count %r, using 1", raw_value
            )
            return 1
        if workers <= 0:
            logger.warning(
                "Invalid kvcodec layerwise worker count %r, using 1", raw_value
            )
            return 1
        return workers

    def _get_kvcodec_layerwise_executor(self) -> ThreadPoolExecutor:
        with self._kvcodec_layerwise_executor_lock:
            if self._kvcodec_layerwise_executor is None:
                self._kvcodec_layerwise_executor = ThreadPoolExecutor(
                    max_workers=self.kvcodec_layerwise_workers,
                    thread_name_prefix="lmcache-kvcodec-layerwise",
                )
                logger.info(
                    "Initialized kvcodec layerwise encode executor with %d workers",
                    self.kvcodec_layerwise_workers,
                )
            return self._kvcodec_layerwise_executor

    def _serialize_kvcodec_layer_group(
        self,
        serializer,
        memory_objs: list[MemoryObj],
        layer_start_idx: int,
    ) -> MemoryObj:
        try:
            return serializer.serialize_layer_group(memory_objs, layer_start_idx)
        finally:
            for memory_obj in memory_objs:
                memory_obj.ref_count_down()

    def _submit_kvcodec_layer_group(
        self,
        serializer,
        memory_objs: list[MemoryObj],
        layer_start_idx: int,
    ):
        retained_objs = []
        try:
            for memory_obj in memory_objs:
                memory_obj.ref_count_up()
                retained_objs.append(memory_obj)
            return self._get_kvcodec_layerwise_executor().submit(
                self._serialize_kvcodec_layer_group,
                serializer,
                retained_objs,
                layer_start_idx,
            )
        except Exception:
            for memory_obj in retained_objs:
                memory_obj.ref_count_down()
            raise

    def _put_kvcodec_encoded_groups(
        self,
        base_keys: list[CacheEngineKey],
        encoded_groups: list[list[MemoryObj]],
    ) -> None:
        remote_backend = self.storage_manager.storage_backends.get("RemoteBackend")
        if remote_backend is None or remote_backend.connection is None:
            raise RuntimeError(
                "kvcodec layerwise overlap requires an active RemoteBackend"
            )
        if getattr(remote_backend, "_mla_worker_id_as0_mode", False):
            logger.info("Skipping kvcodec layerwise put in MLA worker-id-as-0 mode")
            return
        connection = remote_backend.connection
        if hasattr(connection, "getWrappedConnector"):
            connection = connection.getWrappedConnector()

        put_futures = []
        for key, groups in zip(base_keys, encoded_groups, strict=False):
            if any(group is None for group in groups):
                raise RuntimeError(f"Missing kvcodec encoded group for key {key}")
            put_futures.append(
                asyncio.run_coroutine_threadsafe(
                    connection.put(key, groups),
                    remote_backend.loop,
                )
            )

        for future in put_futures:
            future.result(remote_backend.blocking_timeout_secs)

    def post_init(self, **kwargs) -> None:
        if "async_lookup_server" in kwargs:
            self.async_lookup_server = kwargs.pop("async_lookup_server")
            self.storage_manager.post_init(async_lookup_server=self.async_lookup_server)
        if not self.post_inited:
            logger.info("Post-initializing LMCacheEngine")
            self.gpu_connector.initialize_kvcaches_ptr(**kwargs)
            self.post_inited = True

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def store(
        self,
        tokens: Optional[Union[torch.Tensor, list[int]]] = None,
        hashes: Optional[List[int]] = None,
        offsets: Optional[List[int]] = None,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """Store the tokens/hashes and mask into the cache engine.

        :param Optional[torch.Tensor] tokens: The tokens of the corresponding KV caches.

        :param Optional[List[int]] hashes: The hashes of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched,
            and the Falses will ALWAYS be at the PREFIX of the tensor.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.
            Should include KV cache specific information (e.g., paged KV buffer
            and the page tables).

        :raises: ValueError if the number of Falses in the mask is not a
            multiple of the chunk size.
        """
        if self._is_passive():
            logger.debug(f"rank={self.metadata.worker_id} ignore store")
            return

        if mask is not None:
            num_to_store_tokens = torch.sum(mask).item()
        elif tokens is not None:
            num_to_store_tokens = len(tokens)
        elif hashes is not None:
            assert offsets is not None, (
                "Offsets should be set when hashes are provided during store"
            )
            num_to_store_tokens = sum(offsets)
            kwargs["slot_mapping"] = torch.tensor(
                kwargs["slot_mapping"], dtype=torch.long, device="cuda"
            )

        assert tokens is not None or hashes is not None, (
            "Either 'tokens' or 'hashes' must be provided."
        )

        monitor_req_id = self.stats_monitor.on_store_request(num_to_store_tokens)

        starts = []
        ends = []
        keys = []
        memory_objs = []

        offload_time = 0.0
        put_time = 0.0
        tot_kv_size = 0
        tot_token_num = 0
        t = time.perf_counter()

        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        for start, end, key in self.token_database.process_tokens(
            tokens,
            hashes,
            offsets,
            mask,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)
            # Allocate the memory object
            num_tokens = end - start
            kv_shape = self.gpu_connector.get_shape(num_tokens)
            kv_dtype = self.metadata.kv_dtype

            # TODO (Jiayi): should be batched in the future
            memory_obj = self.storage_manager.allocate(
                kv_shape,
                kv_dtype,
                busy_loop=self.force_store_wait,
            )
            if memory_obj is None:
                logger.warning(
                    "Local cpu memory under pressure so"
                    " choosing to not store the KV cache."
                )
                break

            starts.append(start)
            ends.append(end)
            keys.append(key)
            memory_objs.append(memory_obj)
            tot_kv_size += memory_obj.get_size()
            tot_token_num += num_tokens

        # memory_objs might be empty, directly return to avoid sending tokens
        if not memory_objs:
            return
        self.gpu_connector.batched_from_gpu(memory_objs, starts, ends, **kwargs)
        offload_time += time.perf_counter() - t

        t = time.perf_counter()

        transfer_spec = kwargs.get("transfer_spec", None)
        self.storage_manager.batched_put(keys, memory_objs, transfer_spec=transfer_spec)
        put_time += time.perf_counter() - t

        tot_time = offload_time + put_time

        logger.info(
            "Stored %d out of total %d tokens. size: %.4f gb, cost %.4f ms, "
            "throughput: %.4f GB/s; offload_time: %.4f ms, put_time: %.4f ms",
            tot_token_num,
            num_to_store_tokens,
            tot_kv_size / 1024**3,
            tot_time * 1000,
            tot_kv_size / tot_time / 1024**3,
            offload_time * 1000,
            put_time * 1000,
        )

        self.stats_monitor.on_store_finished(monitor_req_id, tot_token_num)

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def store_layer(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Generator[None, None, None]:
        """
        Store the KV cache in a layerwise manner.

        :param torch.Tensor tokens: The tokens of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.

        return: A generator that yields None. In the first iteration, the
            generator allocates the memory objects for all layers and moves
            the KV cache of the first layer from GPU to CPU. In the next
            iterations, it moves the KV cache of layer i from GPU to the memory
            objects (on CPU) and puts the memory objects of layer i-1 to the
            storage backends. In the last iteration, it puts the memory objects
            of the last layer to the storage backends.
        """

        if mask is not None:
            num_to_store_tokens = torch.sum(mask).item()
        else:
            num_to_store_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_store_request(num_to_store_tokens)

        starts = []
        ends = []
        keys = []
        base_keys = []
        memory_objs = []
        tot_token_num = 0
        kv_dtype = self.metadata.kv_dtype
        use_kvcodec_layerwise_overlap = (
            self.config.remote_serde == "kvcodec"
            and "RemoteBackend" in self.storage_manager.storage_backends
        )
        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        for start, end, key in self.token_database.process_tokens(
            tokens=tokens, mask=mask, request_configs=request_configs
        ):
            assert isinstance(key, CacheEngineKey)

            chunk_key = CacheEngineKey(
                key.fmt,
                key.model_name,
                key.world_size,
                key.worker_id,
                key.chunk_hash,
                key.request_configs,
            )
            keys_multi_layer = chunk_key.split_layers(self.num_layers)
            contains_key = (
                chunk_key if use_kvcodec_layerwise_overlap else keys_multi_layer[0]
            )
            # Only check the first layer for normal layerwise storage. Kvcodec
            # stores all encoded video groups under the original chunk key.
            if self.storage_manager.contains(contains_key):
                continue

            # Allocate the memory object
            num_tokens = end - start
            kv_shape_single_layer = self.gpu_connector.get_shape(num_tokens)

            memory_objs_multi_layer = self.storage_manager.batched_allocate(
                kv_shape_single_layer,
                kv_dtype,
                batch_size=self.num_layers,
                fmt=self.fmt,
                busy_loop=self.force_store_wait,
            )

            if memory_objs_multi_layer is None:
                logger.warning(
                    "Local cpu memory under pressure so"
                    " choosing to not store the KV cache."
                )
                break

            starts.append(start)
            ends.append(end)
            keys.append(keys_multi_layer)
            base_keys.append(chunk_key)
            memory_objs.append(memory_objs_multi_layer)
            tot_token_num += num_tokens

        if keys:
            # Transpose the keys and memory objects into layer major format
            memory_objs = [list(row) for row in zip(*memory_objs, strict=False)]
            keys = [list(row) for row in zip(*keys, strict=False)]

            assert isinstance(
                self.gpu_connector,
                (
                    VLLMPagedMemLayerwiseGPUConnector,
                    VLLMBufferLayerwiseGPUConnector,
                    SGLangLayerwiseGPUConnector,
                ),
            )

            mem_obj_generator = self.gpu_connector.batched_from_gpu(
                memory_objs, starts, ends, **kwargs
            )

            next(mem_obj_generator)

            if use_kvcodec_layerwise_overlap:
                serializer = self._get_serializer("kvcodec")
                layers_per_video = 3
                num_videos = (self.num_layers + layers_per_video - 1) // layers_per_video
                encoded_groups = [
                    [None] * num_videos
                    for _ in range(len(base_keys))
                ]
                pending_encode_futures = []

                for layer_id in range(self.num_layers):
                    yield
                    next(mem_obj_generator)

                    is_group_end = (
                        (layer_id + 1) % layers_per_video == 0
                        or layer_id == self.num_layers - 1
                    )
                    if not is_group_end:
                        continue

                    group_start = layer_id - (layer_id % layers_per_video)
                    group_end = layer_id + 1
                    video_idx = group_start // layers_per_video
                    for chunk_idx in range(len(base_keys)):
                        group_objs = [
                            memory_objs[group_layer][chunk_idx]
                            for group_layer in range(group_start, group_end)
                        ]
                        future = self._submit_kvcodec_layer_group(
                            serializer,
                            group_objs,
                            group_start,
                        )
                        pending_encode_futures.append(
                            (future, chunk_idx, video_idx, group_start, group_end)
                        )
                    logger.info(
                        "Submitted kvcodec encode group layers [%d, %d) for %d chunks",
                        group_start,
                        group_end,
                        len(base_keys),
                    )

                for future, chunk_idx, video_idx, group_start, group_end in (
                    pending_encode_futures
                ):
                    encoded_groups[chunk_idx][video_idx] = future.result()
                    logger.info(
                        "Finished kvcodec encode group layers [%d, %d) for chunk %d",
                        group_start,
                        group_end,
                        chunk_idx,
                    )

                self._put_kvcodec_encoded_groups(base_keys, encoded_groups)
            else:
                for layer_id in range(self.num_layers):
                    yield
                    next(mem_obj_generator)
                    self.storage_manager.batched_put(keys[layer_id], memory_objs[layer_id])
        else:
            # If no cache are found, we still need to yield to avoid
            # `StopIteration`
            for layer_id in range(self.num_layers):
                yield

        self.stats_monitor.on_store_finished(monitor_req_id, tot_token_num)
        logger.debug(f"Stored {tot_token_num} out of total {len(tokens)} tokens")
        yield

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def retrieve(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Retrieve the KV caches from the cache engine. And put the retrieved
        KV cache to the serving engine via the GPU connector.

        :param torch.Tensor tokens: The tokens of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched,
            and the Falses will ALWAYS be at the PREFIX of the tensor.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.
            Should include KV cache specific information (e.g., paged KV buffer
            and the page tables).

        :return: the boolean mask indicating which tokens are retrieved. The
            length of the mask should be the same as the tokens. On CPU.

        :raises: ValueError if the number of Falses in the mask is not a
            multiple of the chunk size.
        """
        tot_kv_size = 0
        t = time.perf_counter()

        if mask is not None:
            num_required_tokens = torch.sum(mask).item()
        else:
            num_required_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_retrieve_request(num_required_tokens)

        ret_mask = torch.zeros(len(tokens), dtype=torch.bool, device="cpu")

        reordered_chunks: List[Tuple[CacheEngineKey, MemoryObj, int, int]] = []
        if not self._is_passive():
            if self.async_loading:
                reordered_chunks, tot_kv_size = self._async_process_tokens_internal(  # noqa: E501
                    tokens,
                    mask,
                    ret_mask,
                    **kwargs,
                )
            else:
                reordered_chunks, tot_kv_size = self._process_tokens_internal(
                    tokens,
                    mask,
                    ret_mask,
                    **kwargs,
                )
        if self.save_only_first_rank:
            with torch.cuda.stream(self.broadcast_stream):
                self._broadcast_or_receive_memory_objs(
                    reordered_chunks,
                    ret_mask,
                )

            # if self.gpu_connector has load_stream, self.broadcast_stream is equals
            # to self.gpu_connector.load_stream, the broadcast and to_gpu operation
            # will execute sequentially within the stream.
            # if self.gpu_connector does not have load_stream, self.broadcast_stream
            # is created by torch.cuda.Stream(), we need to synchronize broadcast
            # operation, and then process to_cpu operation.
            if not hasattr(self.gpu_connector, "load_stream"):
                self.broadcast_stream.synchronize()

        # NOTE(Jiayi): memory_obj doesn't have to be a pinned
        # cpu tensor for the sake of performance.
        # For example, disk->gpu is faster than disk->cpu->gpu.
        # RDMA is another example.
        # Liang: 已将batched_to_gpu移动到_process_tokens_internal中，
        # 在每次batched_get后立即传输，以减少显存占用峰值

        # TODO(Jiayi): Remove the following for loop with batched operations
        # TODO(Jiayi): Need to refactor the `remove_after_retrieve` logic.
        for key, memory_obj, _, _ in reordered_chunks:
            if self.remove_after_retrieve and not self._is_passive():
                self.storage_manager.remove(key)
            memory_obj.ref_count_down()

        onload_time = time.perf_counter() - t

        retrieved_tokens = torch.sum(ret_mask)
        self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
        logger.info(
            "Retrieved %d out of %d required tokens (from %d total tokens)."
            " size: %.4f gb,"
            " cost %.4f ms, throughput: %.4f GB/s;",
            retrieved_tokens,
            num_required_tokens,
            len(tokens),
            tot_kv_size / 1024**3,
            onload_time * 1000,
            tot_kv_size / onload_time / 1024**3 if onload_time > 0 else 0,
        )
        return ret_mask

    # TODO(Liang): 修改成动态调度，根据当前请求，动态调整worker数量
    def _kvcodec_scheduler(self, num_videos: int) -> int:
        """KVCodec decoding scheduler to determine how many workers to use.
        
        Args:
            num_videos: Total number of videos to decode
            
        Returns:
            Number of workers to use for this request
        """
        # Simple scheduling strategy: use min(num_videos, max_workers)
        # This ensures we don't create more workers than needed
        num_workers = min(num_videos, self.kvcodec_max_workers)
        logger.debug(f"KVCodec scheduler: {num_videos} videos, using {num_workers} workers")
        return num_workers

    # Liang: add kvcodec support for async layerwise retrieval
    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def retrieve_kvcodec(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        req_id: Optional[str] = None,
        finish_callback: Optional[Callable[[str], None]] = None,
        deserialize_signal: Optional[Any] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Asynchronously retrieve KV caches layer by layer with kvcodec.
        
        This function retrieves complete memory objects (all layers) using the
        standard retrieve logic, then decodes and transfers them to GPU layer
        by layer in a background thread. Returns immediately after starting
        the background loading, and calls the callback after the first layer
        is completed.
        
        :param torch.Tensor tokens: The tokens of the corresponding KV caches.
        :param Optional[torch.Tensor] mask: The mask for the tokens.
        :param Optional[str] req_id: The request ID for tracking.
        :param Optional[Callable[[str], None]] finish_callback: Callback 
            function to be called after the whole request is loaded, with req_id 
            as parameter.
        :param deserialize_signal: Optional signal manager for pipeline inference
        :param **kwargs: Additional arguments for the storage backend and GPU connector.
        :return: The boolean mask indicating which tokens are retrieved.
        """
        # Initialize and set deserialize_signal and request_id for pipeline inference
        # These are managed as global state in forward_context module
        from vllm.forward_context import set_signal_for_layer, set_request_id
        
        # Set the signal and request_id for this retrieval
        set_signal_for_layer(deserialize_signal)
        set_request_id(req_id)
        logger.info(f"[PIPELINE] Setting signal for layer: {deserialize_signal}")
        if deserialize_signal is not None and req_id is not None:
            logger.info(f"[PIPELINE] Initialized pipeline signal for request {req_id}")

        self.gpu_connector.initialize_kvcaches_ptr(**kwargs)
        
        t = time.perf_counter()
        if mask is not None:
            num_required_tokens = torch.sum(mask).item()
        else:
            num_required_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_retrieve_request(num_required_tokens)

        ret_mask = torch.zeros(len(tokens), dtype=torch.bool, device="cpu")

        # Step 1: Process tokens to get keys and locations
        # We'll fetch data layer by layer in the background worker
        block_mapping: dict[str, list[tuple[CacheEngineKey, int, int]]] = defaultdict(list)
        
        if not self._is_passive():
            request_configs = kwargs.get("request_configs")
            if request_configs is not None and len(request_configs) != 0:
                assert isinstance(request_configs, dict)
            
            for start, end, key in self.token_database.process_tokens(
                tokens=tokens,
                mask=mask,
                request_configs=request_configs,
            ):
                assert isinstance(key, CacheEngineKey)

                chunk_key = CacheEngineKey(
                    key.fmt,
                    key.model_name,
                    key.world_size,
                    key.worker_id,
                    key.chunk_hash,
                    key.request_configs,
                )
                location = self.storage_manager.contains(chunk_key)
                if location is None:
                    break
                
                ret_mask[start:end] = True
                block_mapping[location].append((chunk_key, start, end))

        if len(block_mapping) == 0:
            # No cache found
            retrieved_tokens = torch.sum(ret_mask)
            self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
            logger.info(
                f"Retrieved {retrieved_tokens} out of {num_required_tokens} "
                f"tokens (no cache found)"
            )
            return ret_mask

        # Step 2: Get deserializer to decode layers
        # Liang: 使用在__init__中初始化的deserializer，避免每次调用都重新创建
        assert self.remote_deserializer is not None, \
            "remote_deserializer should be initialized in __init__ when remote_serde is set"
        deserializer = self.remote_deserializer
        
        # Step 3: Define background worker for layerwise decoding and transfer
        def _layerwise_load_worker(finish_callback: Callable[[str], None]):
            try:
                layers_per_video = 3
                num_videos = (self.num_layers + layers_per_video - 1) // layers_per_video

                logger.info(f"Starting layerwise decode for request {req_id}, "
                           f"{self.num_layers} layers, {num_videos} videos (multiprocess)")

                full_slot_mapping = kwargs.get('slot_mapping', None)
                if full_slot_mapping is None:
                    raise ValueError("slot_mapping is required for direct decoding")
                gpu_id = torch.cuda.current_device()
                slot_mapping_cuda = full_slot_mapping.to(f'cuda:{gpu_id}').contiguous()
                kv_caches = self.gpu_connector.kvcaches
                page_buffer_size = self.gpu_connector.page_buffer_size

                # Ablation: raw FP16 path (no video decode)
                if os.environ.get("ABLATION_NO_COMPRESSION", "0") == "1":
                    t_fetch_start = time.perf_counter()
                    memory_objs = []

                    for location, blocks in block_mapping.items():
                        backend = self.storage_manager.storage_backends.get(location)
                        for key, start, end in blocks:
                            for video_idx in range(num_videos):
                                memory_obj = backend.batched_get_serialized_layer(key, video_idx)
                                if memory_obj is None:
                                    continue

                                serialized_data = memory_obj.raw_data
                                chunk_tensor, tensor_shape, num_layers_in_chunk = \
                                    deserializer._deserialize_raw_fp16(serialized_data)

                                start_layer = video_idx * layers_per_video
                                end_layer = min(start_layer + layers_per_video, self.num_layers)

                                # chunk_tensor: [2, num_layers_in_chunk, num_tokens, num_heads, head_size]
                                chunk_gpu = chunk_tensor.to(f'cuda:{gpu_id}')
                                num_tokens = chunk_tensor.shape[2]

                                # Write each layer directly to kv_caches using slot_mapping
                                # kv_caches[layer]: [2, num_pages, page_size, num_heads, head_size]
                                for local_i, layer_id in enumerate(range(start_layer, end_layer)):
                                    kv_cache = kv_caches[layer_id]
                                    # chunk_gpu[:, local_i]: [2, num_tokens, num_heads, head_size]
                                    layer_data = chunk_gpu[:, local_i, :, :, :]
                                    # Use slot_mapping to scatter tokens into paged memory
                                    valid_slots = slot_mapping_cuda[:num_tokens]
                                    valid_mask = valid_slots >= 0
                                    valid_slots_filtered = valid_slots[valid_mask]
                                    if valid_slots_filtered.numel() == 0:
                                        continue
                                    page_size = kv_cache.shape[2]
                                    page_indices = valid_slots_filtered // page_size
                                    page_offsets = valid_slots_filtered % page_size
                                    # kv_cache shape: [2, num_pages, page_size, num_heads, head_size]
                                    kv_cache[:, page_indices, page_offsets, :, :] = \
                                        layer_data[:, valid_mask, :, :].to(kv_cache.dtype)

                                    if deserialize_signal is not None and req_id is not None:
                                        deserialize_signal.set_layer_ready(req_id, layer_id)

                                memory_objs.append(memory_obj)
                                del chunk_gpu, chunk_tensor

                    t_fetch_end = time.perf_counter()
                    logger.info(f"[ABLATION] Raw FP16 load completed, cost {(t_fetch_end - t_fetch_start) * 1000:.2f} ms")

                    finish_callback(req_id)

                    for memory_obj in memory_objs:
                        memory_obj.ref_count_down()

                    if self.remove_after_retrieve and not self._is_passive():
                        for location, blocks in block_mapping.items():
                            keys = [key for key, _, _ in blocks]
                            for key in keys:
                                self.storage_manager.remove(key)

                    onload_time = time.perf_counter() - t
                    retrieved_tokens = torch.sum(ret_mask)
                    self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
                    logger.info(
                        "[ABLATION] Retrieved %d out of %d required tokens. cost %.4f ms;",
                        retrieved_tokens, num_required_tokens, onload_time * 1000,
                    )
                    return

                # ShadowServe baseline: lz4 decompress + CPU dequantize + paged memory write
                if os.environ.get("BASELINE_SHADOWSERVE", "0") == "1":
                    from concurrent.futures import ThreadPoolExecutor, as_completed
                    t_fetch_start = time.perf_counter()
                    memory_objs = []
                    target_device = kv_caches[0].device

                    # Phase 1: collect all serialized data
                    layer_tasks = []  # (layer_id, serialized_data, memory_obj)
                    for location, blocks in block_mapping.items():
                        backend = self.storage_manager.storage_backends.get(location)
                        for key, start, end in blocks:
                            for video_idx in range(self.num_layers):
                                memory_obj = backend.batched_get_serialized_layer(key, video_idx)
                                if memory_obj is None:
                                    continue
                                layer_tasks.append((video_idx, memory_obj.raw_data, memory_obj))

                    # Phase 2: parallel deserialize (lz4 + dequant release GIL)
                    t_deser_start = time.perf_counter()
                    max_workers = min(len(layer_tasks), 16)
                    deserialized = [None] * len(layer_tasks)

                    def _deser_one(idx, serialized_data):
                        result = deserializer._deserialize_shadowserve(serialized_data)
                        return idx, result

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = [
                            executor.submit(_deser_one, i, task[1])
                            for i, task in enumerate(layer_tasks)
                        ]
                        for future in as_completed(futures):
                            idx, result = future.result()
                            deserialized[idx] = result

                    t_deser_end = time.perf_counter()
                    deser_ms = (t_deser_end - t_deser_start) * 1000

                    # Phase 3: sequential GPU transfer + paged write
                    t_write_start = time.perf_counter()
                    for i, (layer_id, _, memory_obj) in enumerate(layer_tasks):
                        chunk_tensor, tensor_shape, _ = deserialized[i]
                        chunk_gpu = chunk_tensor.to(target_device)
                        num_tokens = chunk_tensor.shape[2]

                        kv_cache = kv_caches[layer_id]
                        layer_data = chunk_gpu[:, 0, :, :, :]
                        valid_slots = slot_mapping_cuda[:num_tokens].to(target_device)
                        valid_mask = valid_slots >= 0
                        valid_slots_filtered = valid_slots[valid_mask]
                        if valid_slots_filtered.numel() > 0:
                            page_size = kv_cache.shape[2]
                            page_indices = valid_slots_filtered // page_size
                            page_offsets = valid_slots_filtered % page_size
                            kv_cache[:, page_indices, page_offsets, :, :] = \
                                layer_data[:, valid_mask, :, :].to(kv_cache.dtype)

                        if deserialize_signal is not None and req_id is not None:
                            deserialize_signal.set_layer_ready(req_id, layer_id)

                        memory_objs.append(memory_obj)
                        del chunk_gpu, chunk_tensor

                    torch.cuda.synchronize(target_device)
                    t_write_end = time.perf_counter()
                    write_ms = (t_write_end - t_write_start) * 1000

                    logger.info(
                        "[BASELINE] ShadowServe decode: %d layers, "
                        "parallel deserialize %.2f ms (%d threads), "
                        "GPU transfer+write %.2f ms, total %.2f ms",
                        len(layer_tasks), deser_ms, max_workers,
                        write_ms, (t_write_end - t_fetch_start) * 1000,
                    )

                    t_fetch_end = time.perf_counter()
                    logger.info(f"[BASELINE] ShadowServe load completed, "
                               f"cost {(t_fetch_end - t_fetch_start) * 1000:.2f} ms")

                    finish_callback(req_id)
                    for memory_obj in memory_objs:
                        memory_obj.ref_count_down()

                    if self.remove_after_retrieve and not self._is_passive():
                        for location, blocks in block_mapping.items():
                            keys = [key for key, _, _ in blocks]
                            for key in keys:
                                self.storage_manager.remove(key)

                    onload_time = time.perf_counter() - t
                    retrieved_tokens = torch.sum(ret_mask)
                    self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
                    logger.info(
                        "[BASELINE] ShadowServe retrieved %d out of %d tokens. cost %.4f ms;",
                        retrieved_tokens, num_required_tokens, onload_time * 1000,
                    )
                    return

                # LLM265 baseline: NVDEC decode + RTN dequantize + paged memory write (via dispatcher)
                if os.environ.get("BASELINE_LLM265", "0") == "1":
                    t_fetch_start = time.perf_counter()
                    memory_objs = []
                    task_ids = {}  # task_id -> (layer_start, nlc)

                    for location, blocks in block_mapping.items():
                        backend = self.storage_manager.storage_backends.get(location)
                        for key, start, end in blocks:
                            for video_idx in range(num_videos):
                                memory_obj = backend.batched_get_serialized_layer(key, video_idx)
                                if memory_obj is None:
                                    continue

                                serialized_data = memory_obj.raw_data
                                (vid_bytes, tensor_shape, nlc, layer_start,
                                 delta_keys, delta_values) = \
                                    deserializer._deserialize_llm265_metadata(serialized_data)

                                _, _nl, num_tokens, num_heads, head_size = tensor_shape

                                task_id = self.decode_dispatcher.submit_llm265_task(
                                    video_bytes=vid_bytes,
                                    kv_caches=kv_caches,
                                    slot_mapping=slot_mapping_cuda,
                                    num_layers_in_chunk=nlc,
                                    layer_start_idx=layer_start,
                                    total_num_layers=self.num_layers,
                                    num_tokens=num_tokens,
                                    num_heads=num_heads,
                                    head_size=head_size,
                                    page_buffer_size=page_buffer_size,
                                    delta_keys=delta_keys,
                                    delta_values=delta_values,
                                )
                                task_ids[task_id] = (layer_start, nlc)
                                memory_objs.append(memory_obj)

                    t_fetch_end = time.perf_counter()
                    logger.info(f"[BASELINE] LLM265 fetch+submit completed, "
                               f"cost {(t_fetch_end - t_fetch_start) * 1000:.2f} ms, "
                               f"{len(task_ids)} tasks submitted")

                    if task_ids:
                        results = self.decode_dispatcher.collect_results(
                            count=len(task_ids), timeout=120.0
                        )
                        for result in results:
                            if result.success:
                                info = task_ids.get(result.task_id)
                                if info is not None:
                                    layer_start, nlc = info
                                    for i in range(nlc):
                                        layer_id = layer_start + i
                                        if deserialize_signal is not None and req_id is not None:
                                            deserialize_signal.set_layer_ready(req_id, layer_id)
                                logger.info(f"[BASELINE] LLM265 task {result.task_id}: "
                                           f"queue={result.profile.queue_wait_ms:.1f}ms "
                                           f"pipeline={result.profile.pipeline_ms:.1f}ms "
                                           f"total={result.profile.total_ms:.1f}ms")
                            else:
                                logger.error(f"LLM265 decode task {result.task_id} failed: {result.error_msg}")

                    finish_callback(req_id)
                    for memory_obj in memory_objs:
                        memory_obj.ref_count_down()

                    if self.remove_after_retrieve and not self._is_passive():
                        for location, blocks in block_mapping.items():
                            keys = [key for key, _, _ in blocks]
                            for key in keys:
                                self.storage_manager.remove(key)

                    onload_time = time.perf_counter() - t
                    retrieved_tokens = torch.sum(ret_mask)
                    self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
                    logger.info(
                        "[BASELINE] LLM265 retrieved %d out of %d tokens. cost %.4f ms;",
                        retrieved_tokens, num_required_tokens, onload_time * 1000,
                    )
                    return

                # Normal path: video decode via multiprocess dispatcher
                task_ids = {}  # task_id -> video_idx
                memory_objs = []
                ipc_tensors = [slot_mapping_cuda]

                t_fetch_start = time.perf_counter()

                for location, blocks in block_mapping.items():
                    backend = self.storage_manager.storage_backends.get(location)
                    for key, start, end in blocks:
                        for video_idx in range(num_videos):
                            memory_obj = backend.batched_get_serialized_layer(key, video_idx)
                            if memory_obj is None:
                                logger.warning(f"Failed to get memory object for key {key}, layer {video_idx}")
                                continue

                            serialized_data = memory_obj.raw_data
                            videos_bytes, tensor_shape, max_key_tensor, max_value_tensor, reshape_params = \
                                deserializer._deserialize_videos_with_metadata(serialized_data)

                            _, _num_layers, num_tokens, num_heads, head_size = tensor_shape
                            start_layer = video_idx * layers_per_video
                            end_layer = min(start_layer + layers_per_video, self.num_layers)

                            max_key_cuda = None
                            if max_key_tensor is not None:
                                max_key_cuda = max_key_tensor.to(f'cuda:{gpu_id}').contiguous()
                                ipc_tensors.append(max_key_cuda)
                            max_value_cuda = None
                            if max_value_tensor is not None:
                                max_value_cuda = max_value_tensor.to(f'cuda:{gpu_id}').contiguous()
                                ipc_tensors.append(max_value_cuda)

                            task_id = self.decode_dispatcher.submit_task(
                                video_bytes=videos_bytes[0],
                                kv_caches=kv_caches,
                                slot_mapping=slot_mapping_cuda,
                                st=start_layer,
                                end=end_layer,
                                seq_len=num_tokens,
                                headnum=num_heads,
                                headdim=head_size,
                                page_buffer_size=page_buffer_size,
                                max_key_tensor=max_key_cuda,
                                max_value_tensor=max_value_cuda,
                                reshape_params=reshape_params,
                            )
                            task_ids[task_id] = video_idx
                            memory_objs.append(memory_obj)

                t_fetch_end = time.perf_counter()
                logger.info(f"[PROFILE] Fetch and submit completed, cost {(t_fetch_end - t_fetch_start) * 1000:.2f} ms, "
                           f"{len(task_ids)} tasks submitted")

                if not task_ids:
                    logger.warning("No chunks were fetched and submitted")
                    return

                results = self.decode_dispatcher.collect_results(
                    count=len(task_ids), timeout=120.0
                )

                completed_videos = set()
                for result in results:
                    if result.success:
                        video_idx = task_ids.get(result.task_id)
                        if video_idx is not None:
                            completed_videos.add(video_idx)
                            logger.info(f"[PROFILE] Task {result.task_id} (video {video_idx}): "
                                       f"queue={result.profile.queue_wait_ms:.1f}ms "
                                       f"ipc_open={result.profile.ipc_open_ms:.1f}ms "
                                       f"pipeline={result.profile.pipeline_ms:.1f}ms "
                                       f"total={result.profile.total_ms:.1f}ms")
                    else:
                        logger.error(f"Decode task {result.task_id} failed: {result.error_msg}")

                for video_idx in sorted(completed_videos):
                    start_layer = video_idx * layers_per_video
                    end_layer = min(start_layer + layers_per_video, self.num_layers)
                    for layer_id in range(start_layer, end_layer):
                        if deserialize_signal is not None and req_id is not None:
                            deserialize_signal.set_layer_ready(req_id, layer_id)

                finish_callback(req_id)
                logger.info(f"[PIPELINE] Request {req_id} completed, "
                           f"{len(completed_videos)}/{num_videos} videos decoded")

                for memory_obj in memory_objs:
                    memory_obj.ref_count_down()

                if self.remove_after_retrieve and not self._is_passive():
                    for location, blocks in block_mapping.items():
                        keys = [key for key, _, _ in blocks]
                        for key in keys:
                            self.storage_manager.remove(key)

                onload_time = time.perf_counter() - t
                retrieved_tokens = torch.sum(ret_mask)
                self.stats_monitor.on_retrieve_finished(
                    monitor_req_id, retrieved_tokens
                )
                logger.info(
                    "Retrieved %d out of %d required tokens (from %d total tokens)."
                    " cost %.4f ms;",
                    retrieved_tokens,
                    num_required_tokens,
                    len(tokens),
                    onload_time * 1000,
                )

                del ipc_tensors

            except Exception as e:
                logger.info(
                    f"Error in layerwise loading worker for request {req_id}: {e}",
                    exc_info=True,
                )
            finally:
                from vllm.forward_context import set_signal_for_layer, set_request_id
                set_signal_for_layer(None)
                set_request_id(None)
                logger.info(f"[PIPELINE] Cleaned up pipeline signal and request_id for request {req_id}")
        
        # Step 4: Start background thread or run synchronously (ablation)
        if os.environ.get("ABLATION_SYNC_RETRIEVE", "0") == "1":
            logger.info(f"[ABLATION] Running retrieve_kvcodec synchronously for request {req_id}")
            _layerwise_load_worker(finish_callback)
        else:
            worker_thread = threading.Thread(
                target=_layerwise_load_worker,
                args=(finish_callback,),
                name=f"lmcache_kvcodec_loader_{req_id}",
                daemon=True,
            )
            worker_thread.start()
        
        
        return ret_mask

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def retrieve_layer(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Generator[Optional[torch.Tensor], None, None]:
        """
        Retrieve the KV cache in a layerwise manner.

        :param torch.Tensor tokens: The tokens of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.

        return: A generator that yields Optional[torch.Tensor]. The tensor will
            be the boolean mask indicating which tokens are retrieved and will
            only be returned in the last iteration. In the first iteration,
            the generator retrieve the memory objects of the first layer from
            the storage backends. In the next iterations, it moves the KV cache
            of layer i from the memory objects (on CPU) to GPU and retrieves
            the memory objects of layer i+1 from the storage backends. In the
            last iteration, it moves the memory objects of the last layer to
            the GPU.
        """

        if mask is not None:
            num_required_tokens = torch.sum(mask).item()
        else:
            num_required_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_retrieve_request(num_required_tokens)

        ret_mask = torch.zeros(len(tokens), dtype=torch.bool, device="cpu")

        starts = []
        ends = []
        keys = []
        locations = []

        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)
        for start, end, key in self.token_database.process_tokens(
            tokens=tokens,
            mask=mask,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)

            keys_multi_layer = key.split_layers(self.num_layers)

            # NOTE: Only check the first layer
            location = self.storage_manager.contains(keys_multi_layer[0])
            if location is None:
                break

            starts.append(start)
            ends.append(end)
            keys.append(keys_multi_layer)
            locations.append(location)

            ret_mask[start:end] = True

        if keys:
            # Transpose the keys into layer major format
            keys_layer_major = [list(row) for row in zip(*keys, strict=False)]

            get_generator = self.storage_manager.layerwise_batched_get(
                keys_layer_major, location=locations
            )

            assert isinstance(
                self.gpu_connector,
                (
                    VLLMPagedMemLayerwiseGPUConnector,
                    VLLMBufferLayerwiseGPUConnector,
                    SGLangLayerwiseGPUConnector,
                ),
            )
            mem_obj_consumer = self.gpu_connector.batched_to_gpu(starts, ends, **kwargs)
            next(mem_obj_consumer)

            to_count_down = []
            for layer_id in range(self.num_layers):
                task = next(get_generator)

                assert task is not None

                if layer_id == 0:
                    # NOTE(Yuwei): For sglang integration we need to provide retrieved
                    # tokens number in the first layer loading since there is no lookup
                    yield torch.sum(ret_mask)
                else:
                    yield None

                mem_objs_layer = task.result()
                mem_obj_consumer.send(mem_objs_layer)
                to_count_down.extend(mem_objs_layer)

            for mem_obj in to_count_down:
                mem_obj.ref_count_down()
        else:
            # If no cache are found, we still need to yield to avoid
            # `StopIteration`
            for layer_id in range(self.num_layers):
                yield None

        yield None

        # synchronize the last layer
        next(mem_obj_consumer)

        retrieved_tokens = torch.sum(ret_mask)
        self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
        logger.info(
            f"Retrieved {retrieved_tokens} "
            f"out of {num_required_tokens} "
            f"out of total {len(tokens)} tokens"
        )

        yield ret_mask

    @_lmcache_nvtx_annotate
    def lookup(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        hashes: Optional[List[int]] = None,
        offsets: Optional[List[int]] = None,
        search_range: Optional[List[str]] = None,
        lookup_id: Optional[str] = None,
        pin: bool = False,
        request_configs: Optional[dict] = None,
    ) -> int:
        """
        Checks the existence of KV cache of the tokens from the cache engine.

        :param Optional[Union[torch.Tensor, List[int]]] tokens: the input tokens,
        with shape [seq_len]

        :param Optional[List[int]] hashes: the input hashes, with length [num_chunks]
        :param Optional[List[int]] offsets: the offsets of each chunk,
        with length [num_chunks]

        :param Optional[List[str]] search_range: The range of storage backends
        to search in. Should be a subset of
        ["LocalCPUBackend", "LocalDiskBackend"] for now.
        If None, search in all backends.

        :param Optional[str] lookup_id: The lookup ID to
            associate with the lookup. When pin is true, this argument is
            required to be not None.

        :param bool pin: If True, pin the KV cache in the storage.

        :param Optional[dict] request_configs: the configs of the request.

        :return: An int indicating how many prefix tokens are cached.
        """

        if tokens is not None:
            self.stats_monitor.on_lookup_request(len(tokens))
        else:
            assert offsets is not None
            assert hashes is not None
            self.stats_monitor.on_lookup_request(sum(offsets))

        try:
            end = 0
            prev_end = 0

            if pin:
                assert lookup_id is not None, "lookup_id is required when pin is True"

            for start, end, key in self.token_database.process_tokens(
                tokens=tokens,
                hashes=hashes,
                offsets=offsets,
                request_configs=request_configs,
            ):
                assert isinstance(key, CacheEngineKey)

                if self.use_layerwise:
                    # TODO(Jiayi): Optimize by checking only the existence of the key
                    # of one layer
                    key_all_layers = key.split_layers(self.num_layers)

                    found = False
                    for key_single_layer in key_all_layers:
                        if self.storage_manager.contains(
                            key_single_layer, search_range, pin
                        ):
                            found = True
                    if found:
                        if pin:
                            self.lookup_pins[lookup_id].extend(  # type: ignore
                                key_all_layers
                            )
                        prev_end = end
                        continue
                    end = prev_end
                    return prev_end
                else:
                    if self.storage_manager.contains(key, search_range, pin):
                        if pin:
                            self.lookup_pins[lookup_id].append(  # type: ignore
                                key
                            )
                        prev_end = end
                        continue

                    end = prev_end
                    return prev_end

            # all tokens where found, return the maximal end
            return end
        finally:
            self.stats_monitor.on_lookup_finished(end)
            # vllm lookup sets pin to True
            if pin:
                self.storage_manager.touch_cache()

    @_lmcache_nvtx_annotate
    def move(
        self,
        tokens: Union[torch.Tensor, List[int]],
        old_position: str,
        new_position: tuple[str, str],
        event_id: str,
        do_copy: bool = True,
    ) -> int:
        """
        Perform cross-node move of the KV cache.
        """

        num_tokens = self.lookup(
            tokens,
            search_range=old_position,
            lookup_id=event_id,
            pin=True,
        )

        if not num_tokens:
            logger.debug("Move is not performed as there are no tokens to move.")
            return 0

        keys = self.lookup_pins[event_id]

        memory_objs = self.storage_manager.batched_get(
            keys=keys,
            location=old_position,
        )
        assert memory_objs is not None, "Failed to get memory objects to move"
        logger.debug(
            f"Trying to send {len(memory_objs)} memory objects to {new_position}"
        )

        # TODO: reduce loops
        token_dim = memory_objs[0].meta.fmt.token_dim()  # type: ignore
        offsets = [m.meta.shape[token_dim] for m in memory_objs]  # type: ignore

        transfer_spec = {
            "peer_init_url": new_position[0],
            "offsets": offsets,
        }

        logger.info(self.storage_manager.storage_backends)
        p2p_backend = self.storage_manager.storage_backends["P2PBackend"]

        future = asyncio.run_coroutine_threadsafe(
            p2p_backend.async_batched_submit_put_task(
                keys,
                memory_objs,  # type: ignore
                transfer_spec=transfer_spec,
            ),
            self.storage_manager.loop,
        )

        future.result()

        if not do_copy:
            self.storage_manager.batched_remove(keys, locations=[old_position])

        logger.debug(f"Moving {num_tokens} token from {old_position} to {new_position}")
        return num_tokens

    # TODO(Jiayi): Add layerwise support.
    @_lmcache_nvtx_annotate
    def async_lookup_and_prefetch(
        self,
        lookup_id: str,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        hashes: Optional[List[int]] = None,
        offsets: Optional[List[int]] = None,
        search_range: Optional[List[str]] = None,
        pin: bool = False,
        request_configs: Optional[dict] = None,
    ) -> None:
        """
        An async version of lookup + prefetch.

        There are three categories of backends:
        (1) sync lookup + sync retrieval (e.g., cpu)
        (2) sync lookup + async retrieval (e.g., disk)
        (3) async lookup + async retrieval (e.g., p2p)
        """

        keys: list[CacheEngineKey] = []
        cum_chunk_lengths = [0]

        # TODO(Jiayi): make token database able to return list.
        for start, end, key in self.token_database.process_tokens(
            tokens=tokens,
            hashes=hashes,
            offsets=offsets,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)
            keys.append(key)
            cum_chunk_lengths.append(end)

        asyncio.run_coroutine_threadsafe(
            self.storage_manager.async_lookup_and_prefetch(
                lookup_id, keys, cum_chunk_lengths, search_range, pin
            ),
            self.storage_manager.loop,
        )

    # TODO(Jiayi): Need to handle the case where `tokens=None`.
    # In this case, we compress all tokens.
    # TODO(Jiayi): support other compression methods.
    @_lmcache_nvtx_annotate
    def compress(
        self,
        tokens: Union[torch.Tensor, List[int]],
        method: str,
        location: str,
        event_id: str,
    ) -> int:
        # Liang: add kvcodec support
        if method not in ["cachegen", "kvcodec"]:
            logger.warning(f"Unsupported compression method: {method}.")
            return 0

        # Liang: 使用缓存的serializer，避免重复创建
        serializer = self._get_serializer(method)

        num_tokens = self.lookup(
            tokens,
            search_range=[location],
            lookup_id=event_id,
            pin=True,
        )

        if not num_tokens:
            logger.debug("Move is not performed as there are no tokens to move.")
            return 0

        keys = self.lookup_pins[event_id]

        memory_objs = self.storage_manager.batched_get(
            keys=keys,
            location=location,
        )
        assert memory_objs is not None, (
            "LMCacheEngine.compress: Failed to get memory objects to compress"
        )

        compressed_memory_objs = []
        for memory_obj in memory_objs:
            assert memory_obj is not None
            compressed_memory_obj = serializer.serialize(memory_obj)
            memory_obj.unpin()
            compressed_memory_objs.append(compressed_memory_obj)

        self.storage_manager.batched_remove(keys, locations=[location])

        self.storage_manager.batched_put(
            keys=keys,
            memory_objs=compressed_memory_objs,
            location=location,
        )

        return num_tokens

    @_lmcache_nvtx_annotate
    def decompress(
        self,
        tokens: Union[torch.Tensor, List[int]],
        method: str,
        location: str,
        event_id: str,
    ) -> int:
        # Liang: add kvcodec support
        if method not in ["cachegen", "kvcodec"]:
            logger.warning(f"Unsupported decompression method: {method}.")
            return 0

        # Liang: 使用缓存的deserializer，避免重复创建
        deserializer = self._get_deserializer(method)

        num_tokens = self.lookup(
            tokens,
            search_range=[location],
            lookup_id=event_id,
            pin=True,
        )

        if not num_tokens:
            logger.debug("there are no tokens to decompress.")
            return 0

        keys = self.lookup_pins[event_id]

        compressed_memory_objs = self.storage_manager.batched_get(
            keys=keys,
            location=location,
        )

        assert compressed_memory_objs is not None, (
            "LMCacheEngine.compress: Failed to get compressed "
            "memory objects to decompress"
        )

        memory_objs = []
        for compressed_memory_obj in compressed_memory_objs:
            assert compressed_memory_obj is not None
            memory_obj = deserializer.deserialize(compressed_memory_obj)
            compressed_memory_obj.unpin()
            memory_objs.append(memory_obj)

        self.storage_manager.batched_remove(keys, locations=[location])

        self.storage_manager.batched_put(
            keys=keys,
            memory_objs=memory_objs,
            location=location,
        )

        return num_tokens

    @_lmcache_nvtx_annotate
    def lookup_unpin(self, lookup_id: str) -> None:
        if lookup_id in self.lookup_pins:
            self.storage_manager.batched_unpin(self.lookup_pins[lookup_id])
            del self.lookup_pins[lookup_id]

    @_lmcache_nvtx_annotate
    def clear(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        locations: Optional[List[str]] = None,
        request_configs: Optional[dict] = None,
    ) -> int:
        # TODO: need to clear by request_configs
        if self.save_only_first_rank:
            if self.metadata.is_first_rank():
                num_removed = self._clear(tokens, locations, request_configs)
                self.broadcast_object_fn(num_removed, self.metadata.first_rank)
                return num_removed
            else:
                num_removed = self.broadcast_object_fn(None, self.metadata.first_rank)
                return int(num_removed)
        return self._clear(tokens, locations, request_configs)

    def _clear(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        locations: Optional[List[str]] = None,
        request_configs: Optional[dict] = None,
    ) -> int:
        assert isinstance(self.storage_manager, StorageManager)
        # Clear all caches if tokens is None
        if tokens is None or len(tokens) == 0:
            num_cleared = self.storage_manager.clear(locations)
            return num_cleared

        num_removed = 0
        # Only remove the caches for the given tokens
        for start, end, key in self.token_database.process_tokens(
            tokens=tokens, request_configs=request_configs
        ):
            assert isinstance(key, CacheEngineKey)
            removed = self.storage_manager.remove(key, locations)
            num_removed += removed
        return num_removed

    @_lmcache_nvtx_annotate
    def health(
        self,
    ) -> int:
        """
        Check the health of the cache engine.
        return: 0 if healthy, otherwise the error code
        """
        return 0 if self.storage_manager.memcheck() else -1

    def close(self) -> None:
        """Close the cache engine and free all the resources"""

        if self._decode_dispatcher is not None:
            self._decode_dispatcher.shutdown()
            self._decode_dispatcher = None

        if self._kvcodec_layerwise_executor is not None:
            self._kvcodec_layerwise_executor.shutdown(wait=True)
            self._kvcodec_layerwise_executor = None

        if self.lmcache_worker is not None:
            self.lmcache_worker.close()

        self.storage_manager.close()

        logger.info("LMCacheEngine closed.")

    def _async_process_tokens_internal(
        self,
        tokens,
        mask,
        ret_mask,
        **kwargs,
    ) -> tuple[list[tuple[CacheEngineKey, MemoryObj, int, int]], int]:
        """
        This function is used to get the memory objects from the event manager.

        Args:
            tokens: Input tokens to process
            mask: Mask indicating valid token positions
            ret_mask: Output mask updated with cache hit positions
            **kwargs: Additional keyword arguments
        """
        assert "req_id" in kwargs, "req_id is required for async loading"
        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        tot_kv_size = 0
        chunks: list[tuple[CacheEngineKey, MemoryObj, int, int]] = []
        future = self.event_manager.pop_event(EventType.LOADING, kwargs["req_id"])

        memory_objs = future.result()
        memory_objs = [mm for m in memory_objs for mm in m]

        # NOTE(Jiayi): here we assume the retrieved memory_objs have
        # the same order as the lookup order.
        # TODO(Jiayi): hashing inside `process_tokens` can be skipped.
        batch_memory_objs = []
        batch_starts = []
        batch_ends = []
        
        for idx, (start, end, key) in enumerate(
            self.token_database.process_tokens(
                tokens=tokens,
                mask=mask,
                request_configs=request_configs,
            )
        ):
            assert isinstance(key, CacheEngineKey)
            memory_obj = memory_objs[idx]
            chunks.append((key, memory_obj, start, end))
            tot_kv_size += memory_obj.get_size()
            ret_mask[start:end] = True
            
            # Liang: 立即传输到GPU以减少显存占用峰值
            batch_memory_objs.append(memory_obj)
            batch_starts.append(start)
            batch_ends.append(end)

        # Liang: 将当前batch的所有memory_objs传输到GPU
        if len(batch_memory_objs) > 0:
            self.gpu_connector.batched_to_gpu(
                batch_memory_objs, batch_starts, batch_ends, **kwargs
            )

        # NOTE: free the memory objects that are not hit.
        for unused_mem_obj in memory_objs[len(chunks) :]:
            unused_mem_obj.ref_count_down()

        return chunks, tot_kv_size

    def _process_tokens_internal(
        self,
        tokens,
        mask,
        ret_mask,
        **kwargs,
    ) -> tuple[list[tuple[CacheEngineKey, MemoryObj, int, int]], int]:
        """Process tokens and populate the reordered lists.

        This function is used to process tokens and populate the reordered lists.

        Args:
            tokens: Input tokens to process
            mask: Mask indicating valid token positions
            ret_mask: Output mask updated with cache hit positions
            **kwargs: Additional keyword arguments
        """

        tot_kv_size = 0
        # location -> [(CacheEngineKey, start, end)]
        block_mapping: dict[str, list[tuple[CacheEngineKey, int, int]]] = defaultdict(
            list
        )

        reordered_chunks: list[tuple[CacheEngineKey, MemoryObj, int, int]] = []

        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        for start, end, key in self.token_database.process_tokens(
            tokens=tokens,
            mask=mask,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)

            if key in self.lookup_cache:
                # TODO(Jiayi): we can reduce the number of `contains` calls
                # by checking the lookup cache first (should be updated in `lookup`)
                pass
            else:
                # NOTE: key should always be in the lookup cache once
                # we support it.
                location = self.storage_manager.contains(key)
                if location is None:
                    break

                # NOTE: Here we make the assumption that the underlying
                # storage backend support pin operation, and the memory
                # object is already pinned in the storage backend.
                ret_mask[start:end] = True

            assert location is not None

            block_mapping[location].append((key, start, end))

        last_failed_block_start = None
        for location, blocks in block_mapping.items():
            keys = [key for key, _, _ in blocks]
            starts = [start for _, start, _ in blocks]
            ends = [end for _, _, end in blocks]
            
            # Liang: 用于收集已传输到GPU的对象大小
            transferred_sizes = []
            kwargs_with_sizes = {**kwargs, 'transferred_sizes': transferred_sizes}
            
            # Liang: 传递gpu_connector和start/end信息，以便在deserialize后立即传输到GPU
            memory_objs = self.storage_manager.batched_get(
                keys=keys,
                location=location,
                gpu_connector=self.gpu_connector,
                starts=starts,
                ends=ends,
                **kwargs_with_sizes
            )
            assert memory_objs is not None, (
                "Failed to get memory objects from storage backend"
            )
            
            for (key, start, end), memory_obj in zip(blocks, memory_objs, strict=False):
                if memory_obj is None:
                    # Liang: None表示数据已在remote_backend中传输到GPU并释放
                    # 这是正常情况，不是错误，跳过即可
                    logger.debug(f"Memory object for key {key} was transferred to GPU and released in remote_backend")
                    continue
                reordered_chunks.append((key, memory_obj, start, end))
                tot_kv_size += memory_obj.get_size()
            
            # Liang: 将已传输对象的大小加入统计
            tot_kv_size += sum(transferred_sizes)

        if last_failed_block_start is not None:
            ret_mask[last_failed_block_start:] = False

            reordered_chunks = [
                (key, memory_obj, start, end)
                for key, memory_obj, start, end in reordered_chunks
                if end < last_failed_block_start
            ]
        return reordered_chunks, tot_kv_size

    def _broadcast_or_receive_memory_objs(
        self,
        reordered_chunks,
        ret_mask,
    ):
        """
        Handles broadcasting or receiving memory objects in a distributed environment.

        This function implements the communication logic where:
        - The first rank (coordinator) broadcasts memory objects and metadata to others
        - Other ranks receive and reconstruct the memory objects

        Parameters:
        reordered_chunks: List of tuples containing [key, memory object, start, end]
        ret_mask: Boolean mask indicating which positions have been processed

        Side Effects:
        - On first rank:
          * Broadcasts chunk count and each chunk's combined metadata
          * Broadcasts tensor data
        - On other ranks:
          * Receives chunk data and populates reordered_chunks
          * Updates ret_mask to mark received positions as True
        """
        if self.metadata.is_first_rank():
            # Broadcast total chunk count
            chunk_count = len(reordered_chunks)
            self.broadcast_object_fn(chunk_count, self.metadata.first_rank)

            # Broadcast each chunk's data
            for key, memory_obj, start, end in reordered_chunks:
                # Combine (start, end) and metadata into single broadcast
                metadata_dict = memory_obj.metadata.to_dict()
                combined_metadata = (start, end, metadata_dict)
                self.broadcast_object_fn(combined_metadata, self.metadata.first_rank)

                # Broadcast tensor data
                tensor_to_broadcast = memory_obj.tensor.to(
                    f"cuda:{self.metadata.worker_id}"
                )
                self.broadcast_fn(tensor_to_broadcast, self.metadata.first_rank)
        else:
            # Receive total chunk count
            chunk_count = self.broadcast_object_fn(None, self.metadata.first_rank)
            if chunk_count is None:
                logger.warning(
                    f"rank={self.metadata.worker_id} received None chunk_count"
                )
                return

            # Fill reordered_chunks with received data
            for _ in range(chunk_count):
                # Receive combined metadata (start, end, metadata_dict)
                combined_metadata = self.broadcast_object_fn(
                    None, self.metadata.first_rank
                )
                if combined_metadata is None:
                    logger.warning(
                        f"rank={self.metadata.worker_id} "
                        "received None combined_metadata"
                    )
                    break
                start, end, metadata_dict = combined_metadata
                ret_mask[start:end] = True

                # Create tensor and receive data
                metadata = MemoryObjMetadata.from_dict(metadata_dict)
                local_rank = self.metadata.worker_id % torch.cuda.device_count()
                tensor = torch.empty(
                    metadata.shape,
                    dtype=metadata.dtype,
                    device=f"cuda:{local_rank}",
                )
                self.broadcast_fn(tensor, self.metadata.first_rank)

                # Create temporary memory object (key not needed for other ranks)
                memory_obj = TensorMemoryObj(
                    raw_data=tensor, metadata=metadata, parent_allocator=None
                )
                reordered_chunks.append((None, memory_obj, start, end))

    def _is_passive(self):
        """
        A 'passive' CacheEngine means that the node itself will not store/retrieve
        the data directly, but from the "active" worker (i.e., rank 0 in MLA)
        """
        return self.save_only_first_rank and not self.metadata.is_first_rank()


class LMCacheEngineBuilder:
    _instances: Dict[str, LMCacheEngine] = {}
    _cfgs: Dict[str, LMCacheEngineConfig] = {}
    _metadatas: Dict[str, LMCacheEngineMetadata] = {}
    _stat_loggers: Dict[str, LMCacheStatsLogger] = {}

    # TODO(Jiayi): Please remove this helper function in the future.
    # Currently, it's only used for testing.
    @staticmethod
    def _Create_memory_allocator(
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        numa_mapping: Optional[NUMAMapping] = None,
    ) -> MemoryAllocatorInterface:
        # NOTE: should remove this function after fixing the unit tests:
        # raise RuntimeError("_Create_memory_allocator is deprecated!")
        extra_config = config.extra_config
        enable_nixl_storage = extra_config is not None and extra_config.get(
            "enable_nixl_storage"
        )

        if enable_nixl_storage:
            # TODO(Jiayi): weird to import from transfer utils.
            # First Party
            from lmcache.v1.transfer_channel.transfer_utils import (
                get_correct_device,
            )

            corrected_device = get_correct_device(
                config.nixl_buffer_device,
                metadata.worker_id,
            )

            buffer = torch.empty(
                config.nixl_buffer_size,
                dtype=torch.uint8,
                device=corrected_device,
            )

            if corrected_device == "cpu":
                torch.cuda.cudart().cudaHostRegister(
                    buffer.data_ptr(), config.nixl_buffer_size, 0
                )
            else:
                logger.info(f"Setting cuda device to {corrected_device} ")
                torch.cuda.set_device(corrected_device)

            return PagedTensorMemoryAllocator(
                buffer,
                torch.Size(metadata.kv_shape),
                metadata.kv_dtype,
                MemoryFormat.KV_2LTD,
            )

        if config.weka_path is not None or config.gds_path is not None:
            assert config.cufile_buffer_size is not None
            return CuFileMemoryAllocator(config.cufile_buffer_size * 1024**2)

        max_local_cpu_size = config.max_local_cpu_size
        # save_only_first_rank only works when use mla
        save_only_first_rank = (
            config.get_extra_config_value("save_only_first_rank", metadata.use_mla)
            and metadata.use_mla
        )
        if save_only_first_rank and metadata.is_first_rank():
            # Only the first rank will save the cache,
            # so we need to set it lager than other ranks
            first_rank_max_local_cpu_size = (
                config.extra_config.get(
                    "first_rank_max_local_cpu_size", max_local_cpu_size
                )
                if config.extra_config
                else max_local_cpu_size
            )
            return MixedMemoryAllocator(
                int(first_rank_max_local_cpu_size * 1024**3),
                numa_mapping=numa_mapping,
            )
        return MixedMemoryAllocator(
            int(max_local_cpu_size * 1024**3),
            numa_mapping=numa_mapping,
        )

    @staticmethod
    def _Create_token_database(
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
    ) -> TokenDatabase:
        if config.enable_blending:
            return SegmentTokenDatabase(config, metadata)
        return ChunkedTokenDatabase(config, metadata)

    @classmethod
    def get_or_create(
        cls,
        instance_id: str,
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        gpu_connector: GPUConnectorInterface,
        broadcast_fn: Callable[[torch.Tensor, int], None],
        broadcast_object_fn: Callable[[Any, int], Any],
    ) -> LMCacheEngine:
        """
        Builds a new LMCacheEngine instance if it doesn't already exist for the
        given ID.

        raises: ValueError if the instance already exists with a different
            configuration.
        """
        logger.info(f"Creating LMCacheEngine instance {instance_id}")
        if instance_id not in cls._instances:
            numa_mapping = NUMADetector.get_numa_mapping(config)
            logger.info(f"NUMA mapping for instance {instance_id}: {numa_mapping}")
            token_database = cls._Create_token_database(config, metadata)
            stat_logger = LMCacheStatsLogger(metadata, log_interval=10)

            engine = LMCacheEngine(
                config,
                metadata,
                token_database,
                gpu_connector,
                broadcast_fn,
                broadcast_object_fn,
            )

            cls._instances[instance_id] = engine
            cls._cfgs[instance_id] = config
            cls._metadatas[instance_id] = metadata
            cls._stat_loggers[instance_id] = stat_logger
            return engine
        else:
            if (
                cls._cfgs[instance_id] != config
                or cls._metadatas[instance_id] != metadata
            ):
                raise ValueError(
                    f"Instance {instance_id} already exists with a different "
                    f"configuration or metadata."
                )
            return cls._instances[instance_id]

    @classmethod
    def get(cls, instance_id: str) -> Optional[LMCacheEngine]:
        """Returns the LMCacheEngine instance associated with the instance ID,
        or None if not found."""
        return cls._instances.get(instance_id)

    @classmethod
    def destroy(cls, instance_id: str) -> None:
        """Close and delete the LMCacheEngine instance by the instance ID"""
        # TODO: unit test for this
        if instance_id in cls._instances:
            stat_logger = cls._stat_loggers[instance_id]
            stat_logger.shutdown()
            engine = cls._instances[instance_id]
            engine.close()
            cls._instances.pop(instance_id, None)
            cls._cfgs.pop(instance_id, None)
            cls._metadatas.pop(instance_id, None)
            cls._stat_loggers.pop(instance_id, None)
            LMCStatsMonitor.DestroyInstance()
