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
from lmcache.v1.memory_management import MemoryFormat, MemoryObj
from lmcache.v1.protocol import (
    ClientCommand,
    ClientMetaMessage,
    ServerMetaMessage,
    ServerReturnCode,
)
from lmcache.v1.storage_backend.connector.base_connector import RemoteConnector
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend

logger = init_logger(__name__)

# Liang: 添加带宽模拟器，用于模拟不同网络条件下的数据传输，不完善，后续需要优化
class BandwidthSimulator:
    """
    带宽模拟器，用于模拟不同网络条件下的数据传输
    支持设置不同的带宽限制（以字节/秒为单位）
    """
    def __init__(self, bandwidth_bytes_per_sec: Optional[float] = None):
        """
        Args:
            bandwidth_bytes_per_sec: 带宽限制（字节/秒）
                例如: 1024*1024 = 1MB/s
                     10*1024*1024 = 10MB/s
                     100*1024*1024 = 100MB/s
                     None = 无限制
        """
        self.bandwidth_bytes_per_sec = bandwidth_bytes_per_sec
        self.last_transfer_time = time.time()
        self.token_bucket = 0.0  # 当前可用的字节数
        self.max_bucket_size = bandwidth_bytes_per_sec * 2 if bandwidth_bytes_per_sec else float('inf')
        
        if bandwidth_bytes_per_sec:
            logger.info(f"带宽限制器已启用: {bandwidth_bytes_per_sec / (1024*1024):.2f} MB/s")
        else:
            logger.info("带宽限制器未启用（无限制）")
    
    async def throttle(self, num_bytes: int):
        """
        根据带宽限制添加延迟
        
        Args:
            num_bytes: 要传输的字节数
        """
        if self.bandwidth_bytes_per_sec is None:
            return  # 无限制，直接返回
        
        current_time = time.time()
        time_elapsed = current_time - self.last_transfer_time
        
        # 补充 token bucket（根据经过的时间）
        self.token_bucket += time_elapsed * self.bandwidth_bytes_per_sec
        self.token_bucket = min(self.token_bucket, self.max_bucket_size)
        
        # 如果可用字节数不足，需要等待
        if self.token_bucket < num_bytes:
            wait_time = (num_bytes - self.token_bucket) / self.bandwidth_bytes_per_sec
            await asyncio.sleep(wait_time)
            self.token_bucket = 0
        else:
            self.token_bucket -= num_bytes
        
        self.last_transfer_time = time.time()
    
    def set_bandwidth(self, bandwidth_bytes_per_sec: Optional[float]):
        """
        动态修改带宽限制
        
        Args:
            bandwidth_bytes_per_sec: 新的带宽限制（字节/秒）
        """
        self.bandwidth_bytes_per_sec = bandwidth_bytes_per_sec
        self.max_bucket_size = bandwidth_bytes_per_sec * 2 if bandwidth_bytes_per_sec else float('inf')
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
        bandwidth_limit_mbps: Optional[float] = 10**4,  # 带宽限制（MB/s）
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

        # 初始化带宽模拟器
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
        view = memoryview(buffer)
        # Liang: 添加开始时间，用于计算接收所有数据的时间
        start_time = time.time()
        while received < n:
            num_bytes = self.client_socket.recv_into(view[received:], n - received)
            if num_bytes == 0:
                return None
            received += num_bytes
            
            # 应用带宽限制
            # await self.bandwidth_simulator.throttle(num_bytes)
        logger.info(f"Received all data time is: {time.time() - start_time:.2f} seconds")
        return memory_obj

    async def exists(self, key: CacheEngineKey) -> bool:
        # logger.debug("Call to exists()!")

        async with self.async_socket_lock:
            self.client_socket.sendall(
                ClientMetaMessage(
                    ClientCommand.EXIST,
                    key,
                    0,
                    MemoryFormat(1),
                    torch.float16,
                    torch.Size([0, 0, 0, 0]),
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
        memory_obj: MemoryObj,
    ):
        # logger.debug("Async call to put()!")

        kv_bytes = memory_obj.byte_array
        kv_shape = memory_obj.get_shape()
        kv_dtype = memory_obj.get_dtype()
        memory_format = memory_obj.get_memory_format()

        # Liang: 修改逻辑，仿真发送数据的时间
        async with self.async_socket_lock:
            meta_msg = ClientMetaMessage(
                ClientCommand.PUT,
                key,
                len(kv_bytes),
                memory_format,
                kv_dtype,
                kv_shape,
            ).serialize()
            await self.loop.sock_sendall(
                self.client_socket,
                meta_msg,
            )

            # 分块发送数据以应用带宽限制
            chunk_size = 65536  # 64KB per chunk
            total_sent = 0
            while total_sent < len(kv_bytes):
                end = min(total_sent + chunk_size, len(kv_bytes))
                chunk = kv_bytes[total_sent:end]
                await self.loop.sock_sendall(self.client_socket, chunk)
                
                # 应用带宽限制
                await self.bandwidth_simulator.throttle(len(chunk))
                total_sent = end

    # TODO(Jiayi): This should be an async function
    @_lmcache_nvtx_annotate
    async def get(self, key: CacheEngineKey) -> Optional[MemoryObj]:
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
                ).serialize()
            )

            data = self.client_socket.recv(ServerMetaMessage.packlength())

        meta = ServerMetaMessage.deserialize(data)
        if meta.code != ServerReturnCode.SUCCESS:
            return None

        async with self.async_socket_lock:
            memory_obj = await self.receive_all(meta)

        return memory_obj

    # TODO
    @no_type_check
    async def list(self) -> List[str]:
        pass

    # Liang: 添加设置带宽限制的接口，后续修改成全局变量
    def set_bandwidth_limit(self, bandwidth_limit_mbps: Optional[float]):
        """
        动态设置带宽限制
        
        Args:
            bandwidth_limit_mbps: 带宽限制（MB/s），None 表示无限制
        
        Examples:
            # 设置为 10 MB/s
            connector.set_bandwidth_limit(10)
            
            # 设置为 100 MB/s
            connector.set_bandwidth_limit(100)
            
            # 移除带宽限制
            connector.set_bandwidth_limit(None)
        """
        bandwidth_bytes_per_sec = None
        if bandwidth_limit_mbps is not None:
            bandwidth_bytes_per_sec = bandwidth_limit_mbps * 1024 * 1024
        self.bandwidth_simulator.set_bandwidth(bandwidth_bytes_per_sec)

    async def close(self):
        async with self.async_socket_lock:
            self.client_socket.close()
        logger.info("Closed the lmserver connection")
