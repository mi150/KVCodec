# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import List, Optional
import time

# First Party
from lmcache.logging import init_logger
from lmcache.observability import LMCStatsMonitor
from lmcache.utils import CacheEngineKey
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.storage_backend.connector.base_connector import RemoteConnector

logger = init_logger(__name__)


class InstrumentedRemoteConnector(RemoteConnector):
    """
    A connector that instruments the underlying connector with
    metrics collection and logging capabilities.
    """

    def __init__(self, connector: RemoteConnector):
        self._connector = connector
        self._stats_monitor = LMCStatsMonitor.GetOrCreate()
        self.name = self.__repr__() 
    
    async def put(self, key: CacheEngineKey, memory_obj) -> None:
        if isinstance(memory_obj, list):
            obj_size = sum(chunk.get_size() for chunk in memory_obj)
        else:
            obj_size = memory_obj.get_size()
        begin = time.perf_counter()
        try:
            await self._connector.put(key, memory_obj)
        finally:
            # Ensure reference count is decreased even if exception occurs
            memory_obj.ref_count_down()

        end = time.perf_counter()
        self._stats_monitor.update_interval_remote_time_to_put((end - begin) * 1000)
        self._stats_monitor.update_interval_remote_write_metrics(obj_size)
        put_ms = (end - begin) * 1000
        logger.info(
            f"[KV_BENCH] remote_put bytes={obj_size} put_ms={put_ms:.3f} key={key}"
        )

    # Liang: 修改get方法，添加layer_idx参数，支持layer-wise执行
    async def get(self, key: CacheEngineKey, layer_idx: Optional[int] = None) -> Optional[MemoryObj]:
        begin = time.perf_counter()
        memory_obj = await self._connector.get(key, layer_idx)
        end = time.perf_counter()
        self._stats_monitor.update_interval_remote_time_to_get((end - begin) * 1000)
        if memory_obj is not None:
            obj_size = memory_obj.get_size()
            self._stats_monitor.update_interval_remote_read_metrics(obj_size)
            get_ms = (end - begin) * 1000
            logger.info(
                f"[KV_BENCH] remote_get bytes={obj_size} get_ms={get_ms:.3f} "
                f"layer_idx={layer_idx} key={key}"
            )
        return memory_obj

    # Delegate all other methods to the underlying connector
    async def exists(self, key: CacheEngineKey) -> bool:
        return await self._connector.exists(key)

    def exists_sync(self, key: CacheEngineKey) -> bool:
        return self._connector.exists_sync(key)

    async def list(self) -> List[str]:
        return await self._connector.list()

    async def close(self) -> None:
        await self._connector.close()

    def getWrappedConnector(self) -> RemoteConnector:
        return self._connector

    def support_ping(self) -> bool:
        return self._connector.support_ping()

    async def ping(self) -> int:
        return await self._connector.ping()

    def support_batched_put(self) -> bool:
        return self._connector.support_batched_put()

    def support_batched_get(self) -> bool:
        return self._connector.support_batched_get()

    def support_batched_async_contains(self) -> bool:
        return self._connector.support_batched_async_contains()

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: List[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        return await self._connector.batched_async_contains(lookup_id, keys, pin)

    def support_batched_get_non_blocking(self) -> bool:
        return self._connector.support_batched_get_non_blocking()

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: List[CacheEngineKey],
    ) -> List[MemoryObj]:
        return await self._connector.batched_get_non_blocking(lookup_id, keys)

    async def batched_get(
        self, keys: List[CacheEngineKey]
    ) -> List[Optional[MemoryObj]]:
        begin = time.perf_counter()
        memory_objs = await self._connector.batched_get(keys)
        end = time.perf_counter()
        get_ms = (end - begin) * 1000
        obj_size = sum(obj.get_size() for obj in memory_objs if obj is not None)
        self._stats_monitor.update_interval_remote_time_to_get(get_ms)
        if obj_size > 0:
            self._stats_monitor.update_interval_remote_read_metrics(obj_size)
        logger.info(
            f"[KV_BENCH] remote_batched_get count={len(keys)} "
            f"bytes={obj_size} get_ms={get_ms:.3f}"
        )
        return memory_objs

    async def batched_put(
        self, keys: List[CacheEngineKey], memory_objs: List[MemoryObj]
    ):
        obj_size = sum(obj.get_size() for obj in memory_objs if obj is not None)
        begin = time.perf_counter()
        result = await self._connector.batched_put(keys, memory_objs)
        end = time.perf_counter()
        put_ms = (end - begin) * 1000
        self._stats_monitor.update_interval_remote_time_to_put(put_ms)
        if obj_size > 0:
            self._stats_monitor.update_interval_remote_write_metrics(obj_size)
        logger.info(
            f"[KV_BENCH] remote_batched_put count={len(keys)} "
            f"bytes={obj_size} put_ms={put_ms:.3f}"
        )
        return result

    def remove_sync(self, key: CacheEngineKey) -> bool:
        return self._connector.remove_sync(key)

    def __repr__(self) -> str:
        return f"InstrumentedRemoteConnector({self._connector})"
