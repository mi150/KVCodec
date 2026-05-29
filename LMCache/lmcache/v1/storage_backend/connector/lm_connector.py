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


def _shape_for_wire(shape: torch.Size) -> torch.Size:
    """The socket protocol carries four shape dims; pad logical 3D KV_T2D."""
    if len(shape) > 4:
        raise ValueError(f"Shape dimension should be <= 4, got {shape}")
    if len(shape) == 4:
        return shape
    return torch.Size(list(shape) + [1] * (4 - len(shape)))


def _shape_from_wire(shape: torch.Size, fmt: MemoryFormat) -> torch.Size:
    """Restore layerwise raw KV_T2D shape after four-dim wire transport."""
    if fmt == MemoryFormat.KV_T2D and len(shape) == 4 and shape[-1] == 1:
        return torch.Size(shape[:-1])
    return shape


# Liang: 添加带宽模拟器，用于模拟不同网络条件下的数据传输，不完善，后续需要优化
class BandwidthSimulator:
    """
    带宽模拟器，用于模拟不同网络条件下的数据传输
    支持设置不同的带宽限制（以字节/秒为单位）
    
    注意：这是真实带宽限制的模拟，不使用 token bucket，
    因为真实网络带宽不会因为之前没有传输而允许突发流量。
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
        
        if bandwidth_bytes_per_sec:
            logger.info(f"带宽限制器已启用: {bandwidth_bytes_per_sec / (1024*1024):.2f} MB/s")
        else:
            logger.info("带宽限制器未启用（无限制）")
    
    async def throttle(self, num_bytes: int):
        """
        根据带宽限制添加延迟
        
        模拟真实网络传输：传输 num_bytes 字节需要等待 num_bytes / bandwidth 秒
        
        Args:
            num_bytes: 要传输的字节数
        """
        if self.bandwidth_bytes_per_sec is None or num_bytes == 0:
            return  # 无限制或无数据，直接返回
        
        # 计算传输这些数据需要的时间
        wait_time = num_bytes / self.bandwidth_bytes_per_sec
        await asyncio.sleep(wait_time)
    
    def set_bandwidth(self, bandwidth_bytes_per_sec: Optional[float]):
        """
        动态修改带宽限制
        
        Args:
            bandwidth_bytes_per_sec: 新的带宽限制（字节/秒）
        """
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
        bandwidth_limit_mbps: Optional[float] = 1280,  # 带宽限制（MB/s）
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
        logical_shape = _shape_from_wire(meta.shape, meta.fmt)
        memory_obj = self.local_cpu_backend.allocate(
            logical_shape,
            meta.dtype,
            meta.fmt,
        )
        if memory_obj is None:
            logger.warning("Failed to allocate memory during remote receive")
            return None

        buffer = memory_obj.byte_array
        
        # Liang: 检查分配的 buffer 是否足够大
        # 在 layer-wise 模式下，服务器返回的 length 可能大于基于 shape 计算的 buffer 大小
        if len(buffer) < n:
            logger.info(
                f"Allocated buffer size ({len(buffer)}) is smaller than required ({n}), "
                f"falling back to BytesBufferMemoryObj"
            )
            # 创建一个足够大的 bytearray 来接收数据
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
            # 使用 BytesBufferMemoryObj 包装，保留原始的 shape/dtype/fmt 信息
            return BytesBufferMemoryObj(
                bytes(buffer),
                MemoryObjMetadata(
                    shape=logical_shape,
                    dtype=meta.dtype,
                    address=0,
                    phy_size=n,
                    ref_count=1,
                    pin_count=0,
                    fmt=meta.fmt,
                ),
            )
        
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
        duration = time.time() - start_time
        if duration > 0:
            bandwidth = received / duration / (1024 * 1024)  # MB/s
            logger.info(f"Received all data: {received} bytes in {duration:.6f} seconds (Bandwidth: {bandwidth:.2f} MB/s)")
            # with open("/data/miliang/vllm-10.2/LMCache/examples/cachegen/time_1gbps.txt", "a") as f:
            #     f.write(f"Received all data: {received} bytes in {duration:.6f} seconds (Bandwidth: {bandwidth:.2f} MB/s)\n")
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

    # Liang: 修改put方法，添加layer_idx参数，支持layer-wise执行
    async def put(
        self,
        key: CacheEngineKey,
        memory_obj,
    ):
        logger.info("Async call to put()!")
        try:
            # 处理 memory_obj 为 list 的情况
            if isinstance(memory_obj, list):
                # 构建带层信息的数据包
                # 格式：[层数(8字节)] + [每层大小(8字节)*N] + [所有层数据]
                import struct

                num_layers = len(memory_obj)
                layer_sizes = [len(layer.byte_array) for layer in memory_obj]

                # 构建头部：层数 + 每层大小
                header = struct.pack('q', num_layers)  # 8字节：层数
                for size in layer_sizes:
                    header += struct.pack('q', size)  # 每层8字节：该层大小
                
                # 连接所有层的数据
                layer_data = b''.join([layer.byte_array for layer in memory_obj])
                
                # 完整数据包 = 头部 + 所有层数据
                kv_bytes = header + layer_data
                
                kv_shape = _shape_for_wire(memory_obj[0].get_shape())
                kv_dtype = memory_obj[0].get_dtype()
                memory_format = memory_obj[0].get_memory_format()
                
                logger.info(f"Sending {num_layers} layers, sizes: {layer_sizes}, total with header: {len(kv_bytes)} bytes")
            else:
                # 兼容单个 memory_obj 的情况
                # 使用层数=0表示非分层数据
                import struct
                header = struct.pack('q', 0)  # 层数为0表示单个chunk
                kv_bytes = header + memory_obj.byte_array
                
                kv_shape = _shape_for_wire(memory_obj.get_shape())
                kv_dtype = memory_obj.get_dtype()
                memory_format = memory_obj.get_memory_format()
        
            # Liang: 修改逻辑，仿真发送数据的时间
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
    # Liang: 修改get方法，添加layer_idx参数，支持layer-wise执行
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
