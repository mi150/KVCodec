# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import List, Optional, no_type_check
import asyncio
import socket
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.memory_management import (
    BytesBufferMemoryObj,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
)
from lmcache.v1.protocol import (
    ClientCommand,
    ClientMetaMessage,
    ServerMetaMessage,
    ServerReturnCode,
)
from lmcache.v1.storage_backend.connector.base_connector import RemoteConnector
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend

logger = init_logger(__name__)

class BandwidthSimulator:
    """Simulate data transfer under a configurable bandwidth limit.

    The limit is expressed in bytes per second. This intentionally does not use
    a token bucket because idle time must not permit burst traffic."""
    def __init__(self, bandwidth_bytes_per_sec: Optional[float] = None):
        """Initialize the bandwidth simulator.

        Args:
            bandwidth_bytes_per_sec: Bandwidth limit in bytes per second, or None for
                unlimited transfer."""
        self.bandwidth_bytes_per_sec = bandwidth_bytes_per_sec
        
        if bandwidth_bytes_per_sec:
            logger.info(f"带宽限制器已启用: {bandwidth_bytes_per_sec / (1024*1024):.2f} MB/s")
        else:
            logger.info("带宽限制器未启用（无限制）")
    
    async def throttle(self, num_bytes: int):
        """Delay a transfer according to the configured bandwidth.

        Args:
            num_bytes: Number of bytes to transfer."""
        if self.bandwidth_bytes_per_sec is None or num_bytes == 0:
            return

        wait_time = num_bytes / self.bandwidth_bytes_per_sec
        await asyncio.sleep(wait_time)
    
    def set_bandwidth(self, bandwidth_bytes_per_sec: Optional[float]):
        """Update the bandwidth limit.

        Args:
            bandwidth_bytes_per_sec: New limit in bytes per second, or None for
                unlimited transfer."""
        self.bandwidth_bytes_per_sec = bandwidth_bytes_per_sec
        if bandwidth_bytes_per_sec:
            logger.info(f"带宽限制已更新为: {bandwidth_bytes_per_sec / (1024*1024):.2f} MB/s")
        else:
            logger.info("带宽限制已禁用")

# TODO: performance optimization for this class, consider using C/C++/Rust
# for communication + deserialization
class LMCServerConnector(RemoteConnector):
    def __init__(
        self,
        host: str,
        port: int,
        loop: asyncio.AbstractEventLoop,
        local_cpu_backend: LocalCPUBackend,
        bandwidth_limit_mbps: Optional[float] = 1280,
    ):
        # NOTE(Jiayi): According to Python documentation:
        # https://docs.python.org/3/library/asyncio-eventloop.html
        # In general, protocol implementations that use transport-based APIs
        # such as loop.create_connection() and loop.create_server() are faster
        # than implementations that work with sockets.
        # However, we use socket here as we need to use the socket.recv_into()
        # to reduce memory copy.

        self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.client_socket.connect((host, port))
        # loop.sock_recv_into(sock, buf)

        self.loop = loop
        self.local_cpu_backend = local_cpu_backend

        bandwidth_bytes_per_sec = None
        if bandwidth_limit_mbps is not None:
            bandwidth_bytes_per_sec = bandwidth_limit_mbps * 1024 * 1024
        self.bandwidth_simulator = BandwidthSimulator(bandwidth_bytes_per_sec)

        self.async_socket_lock = asyncio.Lock()
        logger.info(f"Connected to {host}:{port}")

    # TODO(Jiayi): This should be an async function
    async def receive_all(self, meta: ServerMetaMessage) -> Optional[MemoryObj]:
        received = 0
        n = meta.length

        # TODO(Jiayi): Format will be used once we support
        # compressed memory format
        memory_obj = self.local_cpu_backend.allocate(
            meta.shape,
            meta.dtype,
            meta.fmt,
        )
        if memory_obj is None:
            logger.warning("Failed to allocate memory during remote receive")
            return None

        buffer = memory_obj.byte_array

        if len(buffer) < n:
            logger.info(
                f"Allocated buffer size ({len(buffer)}) is smaller than required ({n}), "
                f"falling back to BytesBufferMemoryObj"
            )

            buffer = bytearray(n)
            view = memoryview(buffer)
            start_time = time.time()
            while received < n:
                num_bytes = self.client_socket.recv_into(view[received:], n - received)
                if num_bytes == 0:
                    return None
                received += num_bytes
            duration = time.time() - start_time
            bandwidth = received / duration / (1024 * 1024)  # MB/s
            logger.info(f"Received all data: {received} bytes in {duration:.6f} seconds (Bandwidth: {bandwidth:.2f} MB/s)")

            return BytesBufferMemoryObj(
                bytes(buffer),
                MemoryObjMetadata(
                    shape=meta.shape,
                    dtype=meta.dtype,
                    address=0,
                    phy_size=n,
                    ref_count=1,
                    pin_count=0,
                    fmt=meta.fmt,
                ),
            )
        
        view = memoryview(buffer)

        start_time = time.time()
        while received < n:
            num_bytes = self.client_socket.recv_into(view[received:], n - received)
            if num_bytes == 0:
                return None
            received += num_bytes

            # await self.bandwidth_simulator.throttle(num_bytes)
        duration = time.time() - start_time
        if duration > 0:
            bandwidth = received / duration / (1024 * 1024)  # MB/s
            logger.info(f"Received all data: {received} bytes in {duration:.6f} seconds (Bandwidth: {bandwidth:.2f} MB/s)")
        else:
            logger.info(f"Received all data: {received} bytes in {duration:.6f} seconds (Duration too short to calculate bandwidth)")
        return memory_obj

    async def exists(self, key: CacheEngineKey) -> bool:
        logger.info("Call to exists()!")

        async with self.async_socket_lock:
            self.client_socket.sendall(
                ClientMetaMessage(
                    ClientCommand.EXIST,
                    key,
                    0,
                    MemoryFormat(1),
                    torch.float16,
                    torch.Size([0, 0, 0, 0]),
                    location=None,
                    layer_idx=None,
                ).serialize()
            )

            response = self.client_socket.recv(ServerMetaMessage.packlength())

        return ServerMetaMessage.deserialize(response).code == ServerReturnCode.SUCCESS

    def exists_sync(self, key: CacheEngineKey) -> bool:
        future = asyncio.run_coroutine_threadsafe(self.exists(key), self.loop)
        try:
            res = future.result()
            return res
        except Exception as e:
            logger.warning(f"lm connector failed in exists: {e}")
            return False

    async def put(
        self,
        key: CacheEngineKey,
        memory_obj,
    ):
        logger.info("Async call to put()!")
        try:

            if isinstance(memory_obj, list):

                import struct

                num_layers = len(memory_obj)
                layer_sizes = [len(layer.byte_array) for layer in memory_obj]

                header = struct.pack('q', num_layers)
                for size in layer_sizes:
                    header += struct.pack('q', size)

                layer_data = b''.join([layer.byte_array for layer in memory_obj])

                kv_bytes = header + layer_data
                
                kv_shape = memory_obj[0].get_shape()
                kv_dtype = memory_obj[0].get_dtype()
                memory_format = memory_obj[0].get_memory_format()
                
                logger.info(f"Sending {num_layers} layers, sizes: {layer_sizes}, total with header: {len(kv_bytes)} bytes")
            else:

                import struct
                header = struct.pack('q', 0)
                kv_bytes = header + memory_obj.byte_array
                
                kv_shape = memory_obj.get_shape()
                kv_dtype = memory_obj.get_dtype()
                memory_format = memory_obj.get_memory_format()

            async with self.async_socket_lock:
                logger.info(f"Sending meta message for key: {key}, shape: {kv_shape}, dtype: {kv_dtype}, memory_format: {memory_format}, length: {len(kv_bytes)}")
                meta_msg = ClientMetaMessage(
                    ClientCommand.PUT,
                    key,
                    len(kv_bytes),
                    memory_format,
                    kv_dtype,
                    kv_shape,
                    location=None,
                    layer_idx=None,
                ).serialize()
                await self.loop.sock_sendall(
                    self.client_socket,
                    meta_msg,
                )
                await self.loop.sock_sendall(self.client_socket, kv_bytes)
        except Exception as e:
            logger.info(f"Error in put: {e}")
            raise

    # TODO(Jiayi): This should be an async function

    @_lmcache_nvtx_annotate
    async def get(self, key: CacheEngineKey, layer_idx: Optional[int] = None) -> Optional[MemoryObj]:
        """
        Get KV cache data from the server.
        
        Args:
            key: the cache engine key
            layer_idx: optional layer index. If None, get all layers; if >= 0, get specific layer
            
        Returns:
            MemoryObj containing the requested data, or None if not found
        """
        # NOTE(Jiayi): Not using any await in the following as
        # we don't want to yield control to other tasks which could
        # sacrifice the performance loading to trade the performance of
        # saving
        async with self.async_socket_lock:
            self.client_socket.sendall(
                ClientMetaMessage(
                    ClientCommand.GET,
                    key,
                    0,
                    MemoryFormat(1),
                    torch.float16,
                    torch.Size([0, 0, 0, 0]),
                    location=None,
                    layer_idx=layer_idx,
                ).serialize()
            )

            data = self.client_socket.recv(ServerMetaMessage.packlength())
            
            meta = ServerMetaMessage.deserialize(data)
            if meta.code != ServerReturnCode.SUCCESS:
                return None

            memory_obj = await self.receive_all(meta)

        return memory_obj

    # TODO
    @no_type_check
    async def list(self) -> List[str]:
        pass

    def set_bandwidth_limit(self, bandwidth_limit_mbps: Optional[float]):
        """Set the simulated bandwidth limit.

        Args:
            bandwidth_limit_mbps: Bandwidth in MB/s, or None for unlimited transfer."""
        bandwidth_bytes_per_sec = None
        if bandwidth_limit_mbps is not None:
            bandwidth_bytes_per_sec = bandwidth_limit_mbps * 1024 * 1024
        self.bandwidth_simulator.set_bandwidth(bandwidth_bytes_per_sec)

    async def close(self):
        async with self.async_socket_lock:
            self.client_socket.close()
        logger.info("Closed the lmserver connection")
