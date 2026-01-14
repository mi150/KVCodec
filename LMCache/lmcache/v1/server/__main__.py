# SPDX-License-Identifier: Apache-2.0
# Standard
import socket
import threading
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.protocol import (
    ClientCommand,
    ClientMetaMessage,
    ServerMetaMessage,
    ServerReturnCode,
)
from lmcache.v1.server.storage_backend import CreateStorageBackend

logger = init_logger(__name__)


class LMCacheServer:
    def __init__(self, host, port, device):
        self.host = host
        self.port = port
        # self.data_store = {}
        self.data_store = CreateStorageBackend(device)
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind((host, port))
        self.server_socket.listen()

    def receive_all(self, client_socket, n):
        data = bytearray()
        while len(data) < n:
            packet = client_socket.recv(n - len(data))
            if not packet:
                return None
            data.extend(packet)
        return data

    def handle_client(self, client_socket):
        try:
            while True:
                logger.info("Waiting for command")
                header = self.receive_all(client_socket, ClientMetaMessage.packlength())
                if not header:
                    logger.info("No header received")
                    break
                meta = ClientMetaMessage.deserialize(header)
                logger.info(f"Received command: {meta.command}")
                match meta.command:
                    case ClientCommand.PUT:
                        logger.info(f"Putting key: {meta.key}, length: {meta.length}")
                        t0 = time.perf_counter()
                        s = self.receive_all(client_socket, meta.length)
                        t1 = time.perf_counter()
                        
                        # 解析数据包，提取层信息
                        # 格式：[层数(4字节)] + [每层大小(4字节)*N] + [所有层数据]
                        import struct
                        
                        # 读取层数
                        num_layers = struct.unpack('i', s[0:4])[0]
                        offset = 4
                        
                        if num_layers > 0:
                            # 有多层数据，读取每层大小
                            layer_sizes = []
                            for i in range(num_layers):
                                size = struct.unpack('i', s[offset:offset+4])[0]
                                layer_sizes.append(size)
                                offset += 4
                            
                            # 分割数据成多层（确保每层是 bytearray）
                            layer_data_list = []
                            for size in layer_sizes:
                                layer_data = bytearray(s[offset:offset+size])  # 显式转换为 bytearray
                                layer_data_list.append(layer_data)
                                offset += size
                            
                            logger.info(f"Received {num_layers} layers, sizes: {layer_sizes}")
                            self.data_store.put(meta, layer_data_list)
                        else:
                            # 单个chunk（向后兼容）
                            single_data = bytearray(s[4:])  # 跳过层数标记，确保是 bytearray
                            logger.info(f"Received single chunk, size: {len(single_data)}")
                            self.data_store.put(meta, single_data)
                        
                        t2 = time.perf_counter()
                        logger.debug(
                            f"Time to receive data: {t1 - t0}, time to store "
                            f"data: {t2 - t1}"
                        )

                    case ClientCommand.GET:
                        t0 = time.perf_counter()
                        # Check if layer_idx is specified
                        if meta.layer_idx is not None and hasattr(self.data_store, 'get_layer'):
                            # Get specific layer
                            lms_memory_obj = self.data_store.get_layer(meta.key, meta.layer_idx)
                            logger.info(f"Getting layer {meta.layer_idx} for key {meta.key}")
                        else:
                            # Get all layers
                            lms_memory_obj = self.data_store.get(meta.key)
                            logger.info(f"Getting all layers for key {meta.key}")
                        t1 = time.perf_counter()
                        if lms_memory_obj is not None:
                            client_socket.sendall(
                                ServerMetaMessage(
                                    ServerReturnCode.SUCCESS,
                                    lms_memory_obj.length,
                                    lms_memory_obj.fmt,
                                    lms_memory_obj.dtype,
                                    lms_memory_obj.shape,
                                ).serialize()
                            )
                            t2 = time.perf_counter()
                            client_socket.sendall(lms_memory_obj.data)
                            t3 = time.perf_counter()
                            logger.debug(
                                f"Time to get data: {t1 - t0}, time to send "
                                f"meta: {t2 - t1}, time to send data: {t3 - t2}"
                            )
                        else:
                            client_socket.sendall(
                                ServerMetaMessage(
                                    ServerReturnCode.FAIL,
                                    0,
                                    MemoryFormat(1),
                                    torch.float16,
                                    torch.Size((0, 0, 0, 0)),
                                ).serialize()
                            )

                    case ClientCommand.EXIST:
                        code = (
                            ServerReturnCode.SUCCESS
                            if self.data_store.contains(meta.key)
                            else ServerReturnCode.FAIL
                        )
                        logger.debug(f"Key exists: {code}")
                        client_socket.sendall(
                            ServerMetaMessage(
                                code,
                                0,
                                MemoryFormat(1),
                                torch.float16,
                                torch.Size((0, 0, 0, 0)),
                            ).serialize()
                        )
                    case ClientCommand.HEALTH:
                        client_socket.sendall(
                            ServerMetaMessage(
                                ServerReturnCode.SUCCESS,
                                0,
                                MemoryFormat(1),
                                torch.float16,
                                torch.Size((0, 0, 0, 0)),
                            ).serialize()
                        )
                        logger.debug("Health check successful")

                    # TODO(Jiayi): Implement List
                    # case ClientCommand.LIST:
                    #     keys = list(self.data_store.list_keys())
                    #     data = "\n".join(keys).encode()
                    #     client_socket.sendall(
                    #         ServerMetaMessage(ServerReturnCode.SUCCESS,
                    #                           len(data)).serialize())
                    #     client_socket.sendall(data)

        finally:
            logger.info("Client disconnected")
            client_socket.close()

    def run(self):
        logger.info(f"Server started at {self.host}:{self.port}")
        try:
            while True:
                client_socket, addr = self.server_socket.accept()
                logger.info(f"Connected by {addr}")
                threading.Thread(
                    target=self.handle_client, args=(client_socket,)
                ).start()
        finally:
            self.server_socket.close()


def main():
    # Standard
    import sys

    if len(sys.argv) not in [3, 4]:
        logger.error(f"Usage: {sys.argv[0]} <host> <port> <storage>(default:cpu)")
        exit(1)

    host = sys.argv[1]
    port = int(sys.argv[2])
    if len(sys.argv) == 4:
        device = sys.argv[3]
    else:
        device = "cpu"

    server = LMCacheServer(host, port, device)
    server.run()


if __name__ == "__main__":
    main()
