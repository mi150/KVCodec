# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import OrderedDict
from typing import List, Optional
import os
import threading

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey, DiskCacheMetadata, _lmcache_nvtx_annotate
from lmcache.v1.protocol import ClientMetaMessage
from lmcache.v1.server.storage_backend.abstract_backend import LMSBackendInterface
from lmcache.v1.server.utils import LMSMemoryObj

logger = init_logger(__name__)


class LMSLocalBackend(LMSBackendInterface):
    def __init__(
        self,
    ) -> None:
        self.dict: OrderedDict[CacheEngineKey, LMSMemoryObj] = OrderedDict()

        self.lock = threading.Lock()

        # TODO(Jiayi): please add evictor

    # TODO
    def list_keys(self) -> List[CacheEngineKey]:
        with self.lock:
            return list(self.dict.keys())

    def contains(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.lock:
            return key in self.dict

    # TODO
    def remove(
        self,
        key: CacheEngineKey,
    ) -> None:
        with self.lock:
            self.dict.pop(key)

    def put(
        self,
        client_meta: ClientMetaMessage,
        kv_chunk_bytes,  # 可以是bytearray或List[bytearray]
    ) -> None:
        """
        Store KV cache data.
        
        Args:
            client_meta: metadata from client
            kv_chunk_bytes: can be bytearray (single chunk) or List[bytearray] (layer-wise)
        """
        with self.lock:
            # Support layer-wise storage
            
            if isinstance(kv_chunk_bytes, list):
                logger.info(f"kv_chunk_bytes type: {type(kv_chunk_bytes[0])}")
                # Store list of layers
                logger.info(f"Storing {len(kv_chunk_bytes)} layers for key {client_meta.key}")
                # Create LMSMemoryObj for each layer with its actual size
                self.dict[client_meta.key] = [LMSMemoryObj(
                    kv_layer_bytes,
                    len(kv_layer_bytes),  # 使用每层的实际大小
                    client_meta.fmt,
                    client_meta.dtype,
                    client_meta.shape,
                ) for kv_layer_bytes in kv_chunk_bytes]
            else:
                # Single chunk (backward compatible)
                self.dict[client_meta.key] = LMSMemoryObj(
                    kv_chunk_bytes,
                    len(kv_chunk_bytes),  # 使用实际大小
                    client_meta.fmt,
                    client_meta.dtype,
                    client_meta.shape,
                )

    @_lmcache_nvtx_annotate
    def get(
        self,
        key: CacheEngineKey,
    ) -> Optional[LMSMemoryObj]:
        with self.lock:
            return self.dict.get(key, None)

    # Liang: 添加get_layer方法，添加layer_idx参数，支持layer-wise执行
    @_lmcache_nvtx_annotate
    def get_layer(
        self,
        key: CacheEngineKey,
        layer_idx: int,
    ) -> Optional[LMSMemoryObj]:
        """
        Get a specific layer of the KV cache.
        
        Args:
            key: cache engine key
            layer_idx: layer index to retrieve
            
        Returns:
            LMSMemoryObj of the specific layer, or None if not found
        """
        with self.lock:
            mem_obj = self.dict.get(key, None)
            if mem_obj is None:
                return None
            logger.info(f"mem_obj type: {type(mem_obj)}")
            # Check if data is a list (layer-wise storage)
            if isinstance(mem_obj, list):
                if 0 <= layer_idx < len(mem_obj):
                    logger.info(f"Returning layer {layer_idx} for key {key}")
                    return mem_obj[layer_idx]  # 返回 LMSMemoryObj
                else:
                    logger.warning(f"Layer index {layer_idx} out of range for key {key} (has {len(mem_obj)} layers)")
                    return None
            else:
                # Not layer-wise storage, return whole chunk if layer_idx is 0
                if layer_idx == 0:
                    return mem_obj  # 返回 LMSMemoryObj
                else:
                    logger.warning(f"Key {key} is not layer-wise stored, but layer_idx {layer_idx} was requested")
                    return None

    def close(self):
        pass


# TODO(Jiayi): please implement the remote disk backend
# class LMSLocalDiskBackend(LMSBackendInterface):
#    pass
