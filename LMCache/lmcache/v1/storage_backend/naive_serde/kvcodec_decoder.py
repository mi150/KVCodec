# video_utils.py
import base64
import tempfile
import time
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GObject', '2.0')
from gi.repository import Gst, GObject
import lmcache.v1.storage_backend.naive_serde.ghetto_nvds_rgb as ghetto_nvds_rgb
import threading
import os
import lz4.frame
import struct as struct_mod
import numpy as np
# 注意：不要设置 CUDA_LAUNCH_BLOCKING=1，这会强制所有 CUDA 操作同步执行，
# 严重影响多 GPU 并行解码性能
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from typing import Any, Optional, Tuple
# Third Party
import torch

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.storage_backend.serde.cachegen_basics import (
    CacheGenGPUEncoderOutput,
)
from lmcache.storage_backend.serde.cachegen_decoder import (
    decode_function_gpu,
    do_dequantize,
)
from lmcache.utils import _lmcache_nvtx_annotate
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import (
    BytesBufferMemoryObj,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.storage_backend.naive_serde.kvcodec_basics import KVCodecConfig
from lmcache.v1.storage_backend.naive_serde.serde import Deserializer
import lmcache.c_ops as c_ops

logger = init_logger(__name__)

# 全局锁，用于保护GStreamer初始化和关键操作
_gst_lock = threading.Lock()
_gst_initialized = False

def _ensure_gst_init():
    """确保GStreamer只初始化一次（线程安全）"""
    global _gst_initialized
    if not _gst_initialized:
        with _gst_lock:
            if not _gst_initialized:  # Double-check locking
                Gst.init(None)
                _gst_initialized = True


class KVCodecDeserializer(Deserializer):
    def __init__(self, config: LMCacheEngineConfig, metadata: LMCacheEngineMetadata):
        self.dtype = metadata.kv_dtype
        self.cachegen_config = KVCodecConfig.from_model_name(metadata.model_name)
        self.chunk_size = config.chunk_size
        self.fmt = metadata.fmt
        self.key_bins = self.make_key_bins(self.cachegen_config)
        self.value_bins = self.make_value_bins(self.cachegen_config)
        
        # 确保GStreamer已初始化
        _ensure_gst_init()
        # 存储metadata用于获取worker信息
        self.metadata = metadata
        
        # 从 kv_shape 中提取 num_heads 和 head_size
        # kv_shape = (num_layer, 2, chunk_size, num_kv_head, head_size)
        self.num_heads = metadata.kv_shape[3]
        self.head_size = metadata.kv_shape[4]
        logger.info(f"KVCodecDeserializer: num_heads={self.num_heads}, head_size={self.head_size}")

    def make_key_bins(self, config: KVCodecConfig) -> torch.Tensor:
        ret = torch.zeros(config.nlayers)
        for spec in config.kspecs:
            ret[spec.start_layer : spec.end_layer] = spec.bins
        return ret.cuda()

    def make_value_bins(self, config: KVCodecConfig) -> torch.Tensor:
        ret = torch.zeros(config.nlayers)
        for spec in config.vspecs:
            ret[spec.start_layer : spec.end_layer] = spec.bins
        return ret.cuda()

    def _deserialize_raw_fp16(self, serialized_bytes: bytes):
        """Ablation mode: deserialize raw FP16 tensor from bytes.

        Returns: (tensor, tensor_shape, num_layers_in_chunk)
            tensor: torch.Tensor [2, num_layers_in_chunk, num_tokens, num_heads, head_size] fp16
            tensor_shape: tuple (2, total_num_layers, num_tokens, num_heads, head_size)
            num_layers_in_chunk: int
        """
        import struct
        header_size = 4 + 4 + 5 * 4  # magic + num_layers_in_chunk + 5 shape ints
        magic, num_layers_in_chunk = struct.unpack_from('Ii', serialized_bytes, 0)
        assert magic == 0xAB1A0001
        shape = struct.unpack_from('5i', serialized_bytes, 8)
        # shape = (2, total_num_layers, num_tokens, num_heads, head_size)

        raw_bytes = serialized_bytes[header_size:]
        tensor = torch.frombuffer(bytearray(raw_bytes), dtype=torch.float16).reshape(
            2, num_layers_in_chunk, shape[2], shape[3], shape[4]
        )
        return tensor, shape, num_layers_in_chunk

    @staticmethod
    def _is_raw_fp16_format(serialized_bytes: bytes) -> bool:
        """Check if serialized data uses the raw FP16 ablation format."""
        import struct
        if len(serialized_bytes) < 4:
            return False
        magic = struct.unpack_from('I', serialized_bytes, 0)[0]
        return magic == 0xAB1A0001

    @staticmethod
    def _is_shadowserve_format(serialized_bytes: bytes) -> bool:
        """Check if serialized data uses the ShadowServe baseline format."""
        if len(serialized_bytes) < 4:
            return False
        magic = struct_mod.unpack_from('I', serialized_bytes, 0)[0]
        return magic == 0xAB2A0001

    def _deserialize_shadowserve(self, serialized_bytes: bytes):
        """Deserialize ShadowServe format: zlib decompress + dequantize to FP16 tensor.

        Returns:
            (tensor, tensor_shape, 1)
            tensor: [2, 1, num_tokens, num_heads, head_size] fp16
            tensor_shape: (2, num_layers, num_tokens, num_heads, head_size)
            1: num_layers_in_chunk (always 1 for ShadowServe per-layer format)
        """
        import time as _time
        t0 = _time.perf_counter()

        if hasattr(serialized_bytes, 'raw_data'):
            raw = serialized_bytes.raw_data
            if hasattr(raw, 'numpy'):
                serialized_bytes = raw.numpy().tobytes()
            else:
                serialized_bytes = bytes(raw)

        header_fmt = 'I5iiiiI'
        header_size = struct_mod.calcsize(header_fmt)
        header = struct_mod.unpack_from(header_fmt, serialized_bytes, 0)

        magic = header[0]
        assert magic == 0xAB2A0001
        tensor_shape = (header[1], header[2], header[3], header[4], header[5])
        layer_idx = header[6]
        max_key_size = header[7]
        max_value_size = header[8]
        compressed_size = header[9]

        offset = header_size
        max_key_bytes = serialized_bytes[offset:offset + max_key_size]
        offset += max_key_size
        max_value_bytes = serialized_bytes[offset:offset + max_value_size]
        offset += max_value_size
        compressed_data = serialized_bytes[offset:offset + compressed_size]

        t1 = _time.perf_counter()
        raw_data = lz4.frame.decompress(compressed_data)
        t2 = _time.perf_counter()

        num_tokens = tensor_shape[2]
        num_heads = tensor_shape[3]
        head_size = tensor_shape[4]
        hidden_size = num_heads * head_size
        layer_bytes = num_tokens * hidden_size

        key_uint8 = torch.frombuffer(bytearray(raw_data[:layer_bytes]), dtype=torch.uint8).reshape(num_tokens, hidden_size)
        value_uint8 = torch.frombuffer(bytearray(raw_data[layer_bytes:]), dtype=torch.uint8).reshape(num_tokens, hidden_size)

        max_key = torch.frombuffer(bytearray(max_key_bytes), dtype=torch.float32)
        max_value = torch.frombuffer(bytearray(max_value_bytes), dtype=torch.float32)

        bins_k = int(self.key_bins[layer_idx].item())
        bins_v = int(self.value_bins[layer_idx].item())
        C_k = bins_k // 2 - 1
        C_v = bins_v // 2 - 1

        t3 = _time.perf_counter()
        key_fp = (key_uint8.float() - (bins_k // 2 - 1)) * (max_key.item() / C_k)
        value_fp = (value_uint8.float() - (bins_v // 2 - 1)) * (max_value.item() / C_v)

        key_fp = key_fp.to(torch.float16).reshape(num_tokens, num_heads, head_size)
        value_fp = value_fp.to(torch.float16).reshape(num_tokens, num_heads, head_size)

        result = torch.stack([key_fp.unsqueeze(0), value_fp.unsqueeze(0)], dim=0)
        t4 = _time.perf_counter()

        logger.info(
            "[ShadowServe] layer %d deserialize: compressed %d B, raw %d B, "
            "header %.2f ms, zlib %.2f ms, dequant %.2f ms, total %.2f ms",
            layer_idx, compressed_size, len(raw_data),
            (t1 - t0) * 1000, (t2 - t1) * 1000,
            (t4 - t3) * 1000, (t4 - t0) * 1000,
        )

        return result, tensor_shape, 1

    @staticmethod
    def _is_llm265_format(serialized_bytes: bytes) -> bool:
        """Check if serialized data uses the LLM265 baseline format."""
        if len(serialized_bytes) < 4:
            return False
        magic = struct_mod.unpack_from('I', serialized_bytes, 0)[0]
        return magic == 0xAB3A0001

    def _deserialize_llm265_metadata(self, serialized_bytes: bytes):
        """Parse LLM265 binary header and extract video bytes + delta tensors."""
        if hasattr(serialized_bytes, 'raw_data'):
            raw = serialized_bytes.raw_data
            if hasattr(raw, 'numpy'):
                serialized_bytes = raw.numpy().tobytes()
            else:
                serialized_bytes = bytes(raw)

        header_fmt = 'I5iiiiiI'
        header_size = struct_mod.calcsize(header_fmt)
        header = struct_mod.unpack_from(header_fmt, serialized_bytes, 0)

        magic = header[0]
        assert magic == 0xAB3A0001
        tensor_shape = (header[1], header[2], header[3], header[4], header[5])
        num_layers_in_chunk = header[6]
        layer_start_idx = header[7]
        delta_key_size = header[8]
        delta_value_size = header[9]
        video_size = header[10]

        offset = header_size
        delta_key_bytes = serialized_bytes[offset:offset + delta_key_size]
        offset += delta_key_size
        delta_value_bytes = serialized_bytes[offset:offset + delta_value_size]
        offset += delta_value_size
        video_bytes = serialized_bytes[offset:offset + video_size]

        delta_key_arr = torch.frombuffer(bytearray(delta_key_bytes), dtype=torch.float32)
        delta_value_arr = torch.frombuffer(bytearray(delta_value_bytes), dtype=torch.float32)

        return (video_bytes, tensor_shape, num_layers_in_chunk, layer_start_idx,
                delta_key_arr, delta_value_arr)

    def _deserialize_videos_with_metadata(self, serialized_bytes: bytes):
        """
        从序列化的 bytes 中提取视频列表、tensor shape、max tensors 和 reshape参数

        支持两种模式：
        1. 完整数据（所有层）：num_videos = 总层数
        2. 单层数据（分层存储）：num_videos = 1

        返回: (videos_bytes: list, tensor_shape: tuple, max_key_tensor: torch.Tensor,
               max_value_tensor: torch.Tensor, reshape_params: dict)
        """
        import struct
        import numpy as np

        # 确保 serialized_bytes 是 bytes-like 对象
        if hasattr(serialized_bytes, 'byte_array'):
            # BytesBufferMemoryObj 或 TensorMemoryObj
            serialized_bytes = serialized_bytes.byte_array
        elif hasattr(serialized_bytes, 'raw_data'):
            # MemoryObj 的 raw_data 属性
            raw = serialized_bytes.raw_data
            if hasattr(raw, 'numpy'):
                serialized_bytes = raw.numpy().tobytes()
            else:
                serialized_bytes = bytes(raw)
        elif hasattr(serialized_bytes, 'numpy'):
            # 直接是 torch.Tensor
            serialized_bytes = serialized_bytes.numpy().tobytes()
        elif isinstance(serialized_bytes, (bytearray, memoryview)):
            # bytearray 或 memoryview，转换为 bytes
            serialized_bytes = bytes(serialized_bytes)
        
        # 首先读取 num_videos (4 bytes)
        num_videos = struct.unpack_from('i', serialized_bytes, 0)[0]
        
        # 计算头部大小: num_videos(4) + shape(20) + video_lengths(num_videos*4) + 
        #              max_key_size(4) + max_value_size(4) + reshape_params(40)
        header_size = 4 + 20 + num_videos * 4 + 8 + 40
        
        # 解包整个头部
        header_format = f"i{'i' * 5}{'i' * num_videos}ii{'i' * 10}"
        header_data = struct.unpack_from(header_format, serialized_bytes, 0)
        
        # 提取数据
        num_videos = header_data[0]
        tensor_shape = tuple(header_data[1:6])  # 5个shape维度
        video_lengths = header_data[6:6+num_videos]  # 视频长度
        max_key_size = header_data[6+num_videos]
        max_value_size = header_data[6+num_videos+1]
        
        # 提取reshape参数（10个int）
        reshape_params = {
            'original_length': header_data[6+num_videos+2],
            'head_num': header_data[6+num_videos+3],
            'head_repeat_times': header_data[6+num_videos+4],
            'height_repeat_times': header_data[6+num_videos+5],
            'chunk_length': header_data[6+num_videos+6],
            'target_group_dim': header_data[6+num_videos+7],
            'repeat_times': header_data[6+num_videos+8],
            'chunk_length_per_repeat': header_data[6+num_videos+9],
            'padded_length_in_hr': header_data[6+num_videos+10],
            'padded_length_in_repeat': header_data[6+num_videos+11]
        }
        
        # logger.info(f"Deserializing: num_videos={num_videos}, shape={tensor_shape}, "
        #            f"video_lengths={video_lengths}, "
        #            f"max_key_size={max_key_size}, max_value_size={max_value_size}, "
        #            f"reshape_params={reshape_params}")
        
        # 从数据部分提取 max tensors
        offset = header_size
        
        # 提取 max_key_bytes
        max_key_bytes = serialized_bytes[offset:offset+max_key_size]
        offset += max_key_size
        
        # 提取 max_value_bytes
        max_value_bytes = serialized_bytes[offset:offset+max_value_size]
        offset += max_value_size
        
        # 将 bytes 转换回 tensor
        # max tensors 是 float32 格式（由 encoder 的 quantize 方法生成）
        # 每层一个全局最大值，对于单层数据 num_elements = 1
        # 根据实际字节数确定元素个数（float32 每个元素 4 字节）
        num_max_elements = max_key_size // 4  # float32 = 4 bytes
        
        # 使用 float32 读取（与 encoder 保持一致）
        max_key_array = np.frombuffer(max_key_bytes, dtype=np.float32)
        max_value_array = np.frombuffer(max_value_bytes, dtype=np.float32)
        
        # 转换为 torch tensor
        max_key_tensor = torch.from_numpy(max_key_array.copy()).to(torch.float32)
        max_value_tensor = torch.from_numpy(max_value_array.copy()).to(torch.float32)
        
        # 从数据部分提取各个视频
        videos_bytes = []
        for length in video_lengths:
            video_data = serialized_bytes[offset:offset+length]
            videos_bytes.append(video_data)
            offset += length
        
        # logger.info(f"Deserialized {len(videos_bytes)} videos, "
                #    f"max_key.shape={max_key_tensor.shape}, "
                #    f"max_value.shape={max_value_tensor.shape}")
        
        return videos_bytes, tensor_shape, max_key_tensor, max_value_tensor, reshape_params
    
    def _decode_single_video_task(self, video_bytes: bytes, st: int, end: int, 
                                   num_tokens: int, gpu_id: int, 
                                   kv_cache_pointers: torch.Tensor, 
                                   slot_mapping: torch.Tensor, 
                                   page_buffer_size: int,
                                   max_key_tensor: Optional[torch.Tensor] = None,
                                   max_value_tensor: Optional[torch.Tensor] = None,
                                   reshape_params: Optional[dict] = None) -> str:
        """
        解码单个视频的任务，直接传输到paged memory
        
        Args:
            video_bytes: 视频的字节数据
            st: 起始层索引
            end: 结束层索引
            num_tokens: token数量
            gpu_id: GPU设备ID
            kv_cache_pointers: 每层page buffer的指针
            slot_mapping: slot映射表
            max_key_tensor: 量化的缩放因子 tensor for key, shape [num_layers] (每层一个全局最大值)
            max_value_tensor: 量化的缩放因子 tensor for value, shape [num_layers] (每层一个全局最大值)
            page_buffer_size: page buffer大小
            
        Returns:
            临时文件路径（用于后续清理）
        """
        temp_video_path = None
        try:
            # 将 bytes 写入临时 MP4 文件
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
                temp_video_path = temp_video.name
                temp_video.write(video_bytes)
            
            # 直接解码到paged memory
            # 将reshape_params字典转换为int64 tensor
            # 顺序: [original_length, head_num, head_repeat_times, height_repeat_times, 
            #        chunk_length, target_group_dim, repeat_times, chunk_length_per_repeat]
            # 必须使用 CPU tensor 或 list，C++ 端不处理 GPU tensor
            reshape_params_tensor = None
            if reshape_params is not None:
                reshape_params_tensor = torch.tensor([
                    reshape_params['original_length'],
                    reshape_params['head_num'],
                    reshape_params['head_repeat_times'],
                    reshape_params['height_repeat_times'],
                    reshape_params['chunk_length'],
                    reshape_params['target_group_dim'],
                    reshape_params['repeat_times'],
                    reshape_params['chunk_length_per_repeat']
                ], dtype=torch.int64, device='cpu')
            
            # 如果有 max tensors，传递它们用于反量化
            if max_key_tensor is not None and max_value_tensor is not None:
                # 将 max tensors 移到正确的 GPU
                max_key_gpu = max_key_tensor.to(f'cuda:{gpu_id}')
                max_value_gpu = max_value_tensor.to(f'cuda:{gpu_id}')

                c_ops.decode_video_to_paged_memory_cpp(
                    temp_video_path,
                    kv_cache_pointers,
                    slot_mapping,
                    int(st),
                    int(end),
                    int(num_tokens),
                    int(gpu_id),
                    int(self.num_heads),
                    int(self.head_size),
                    int(page_buffer_size),
                    max_key_gpu,
                    max_value_gpu,
                    reshape_params_tensor
                )
            else:
                logger.warning("No max tensors available - decoding without dequantization")
                c_ops.decode_video_to_paged_memory_cpp(
                    temp_video_path,
                    kv_cache_pointers,
                    slot_mapping,
                    int(st),
                    int(end),
                    int(num_tokens),
                    int(gpu_id),
                    int(self.num_heads),
                    int(self.head_size),
                    int(page_buffer_size),
                    None,  # max_key_tensor
                    None,  # max_value_tensor
                    reshape_params_tensor
                )
            
            return temp_video_path
            
        except Exception as e:
            logger.error(f"Error decoding video for layers {st}-{end}: {e}")
            # 发生错误时清理临时文件
            if temp_video_path and os.path.exists(temp_video_path):
                os.unlink(temp_video_path)
            raise e

    def _get_gpu_id(self) -> int:
        """
        获取当前worker应该使用的GPU ID
        
        在张量并行模式下，每个worker使用不同的GPU
        """
        if hasattr(self.metadata, 'worker_id'):
            gpu_id = self.metadata.worker_id % torch.cuda.device_count()
            return gpu_id
        # 默认使用GPU 0
        logger.warning("Failed to get GPU ID from metadata, using default 0")
        return 0

    @_lmcache_nvtx_annotate
    def deserialize(
        self, 
        video_bytes: bytes,
        tensor_shape: Tuple[int, int, int, int, int],
        kv_cache_pointers: torch.Tensor,
        slot_mapping: torch.Tensor,
        page_buffer_size: int,
        layer_start_idx: Optional[int] = None,
        req_id: Optional[str] = None,
        deserialize_signal: Optional[Any] = None,
        max_key_tensor: Optional[torch.Tensor] = None,
        max_value_tensor: Optional[torch.Tensor] = None,
        reshape_params: Optional[dict] = None,
    ) -> None:
        """Deserialize video data directly to paged memory.
        
        Args:
            video_bytes: 视频字节数据
            tensor_shape: Tensor形状 (1, num_layers, num_tokens, num_heads, head_size)
            kv_cache_pointers: 每层page buffer的指针
            slot_mapping: slot映射表
            page_buffer_size: page buffer大小
            layer_start_idx: Optional starting layer index. If None, decode all layers.
                           If provided, decode 3 layers starting from this index.
                           For example, layer_start_idx=3 means decode layers 3, 4, 5.
            req_id: Optional request ID for signaling layer completion
            deserialize_signal: Optional LayerDeserializeSignal instance for pipeline inference
            max_key_tensor: 量化的缩放因子 tensor for key, shape [num_layers] (每层一个全局最大值)
            max_value_tensor: 量化的缩放因子 tensor for value, shape [num_layers] (每层一个全局最大值)
            reshape_params: reshape参数字典，包含编码时的关键参数
        
        Returns:
            None (数据已直接写入paged memory)
        """
        # 动态获取当前worker的GPU ID，支持张量并行
        gpu_id = self._get_gpu_id()
        
        temp_file_path = None  # 记录临时文件路径
        _, num_layers, num_tokens, num_heads, head_size = tensor_shape
        
        logger.info(f"Starting deserialization for layers")
        try:    
            # 确定要解码的层范围
            # 每个视频文件包含3层数据
            if layer_start_idx is not None:
                st = layer_start_idx
                end = min(st + 3, num_layers)  # 最多3层，不超过总层数
            else:
                # 如果没有指定起始层，解码所有层
                st = 0
                end = num_layers
            
            # 直接解码到paged memory
            slot_mapping = slot_mapping.to(f'cuda:{gpu_id}')
            t1 = time.perf_counter()
            temp_file_path = self._decode_single_video_task(
                video_bytes, st, end, num_tokens, gpu_id,
                kv_cache_pointers=kv_cache_pointers,
                slot_mapping=slot_mapping,
                page_buffer_size=page_buffer_size,
                max_key_tensor=max_key_tensor,
                max_value_tensor=max_value_tensor,
                reshape_params=reshape_params
            )
            t2 = time.perf_counter()
            logger.info(f"Decode single video task takes {(t2 - t1) * 1000:.6f} msec")
            # Note: Signal setting moved to cache_engine.py after GPU transfer
            return None
            
        except Exception as e:
            import traceback
            error_traceback = traceback.format_exc()
            logger.error(f"Error in deserialize: {type(e).__name__}: {e}\n"
                        f"Full traceback:\n{error_traceback}")
            raise e

        finally:
            # 清理临时文件
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                except Exception as e:
                    logger.warning(f"Failed to delete temp file {temp_file_path}: {e}")

    # =========================================================================
    # 以下是已废弃的 Python 实现方法，保留仅供参考
    # 新代码请使用 C++ 实现的 decode_video_to_paged_memory_cpp
    # =========================================================================
    
    def reverse_one_frame(self, frame, f, token_length = 4000, head_num=32, head_dim = 128):
        """
        输入: 一帧的视频frame 第多少帧f从0开始,该视频包含多少token_length
        输出: (B, 500, 4096)，并给出对应原始 length 索引
        """
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)  # (1,1600,1280,3)

        Ff, Ht, Feat_concat, B = frame.shape 
        # print("test shape frame2",frame.shape)
        x = Ht//head_num#1600//32
        y = Feat_concat//head_dim #1280//128
        num_chunks = y
        length = x*y#一帧有500token
        F = token_length//length #一共有8帧
        # print(x,y,F)
        repeat_times = Ht // head_num  # 1600/32=50
        chunk_length = F * repeat_times  # 8*50=400
        feature_block = Feat_concat // num_chunks  # 1280/10=128

        # 1) permute
        # print("frame shape:", frame.shape)
        # print("frame device:", frame.device)
        # print("frame dtype:", frame.dtype)

        # t = frame.permute(3, 0, 1, 2).contiguous()  # (B,1,Ht,Feat)

        t = frame.permute(3, 0, 1, 2)

        # 2) 切 head
        # head_blocks = list(t.split(head_num, dim=2))  # 50块
        # t = torch.cat(head_blocks, dim=1)  # (B,50,32,1280)
        t = t.reshape(Ff, B, repeat_times, head_num, num_chunks, feature_block) 



        # 3) 拆 Feat_concat
        t = t.reshape(B, repeat_times, head_num, num_chunks, feature_block)  # (3,50,32,10,128)

        # 4) permute 回去
        # t = t.permute(0, 3, 1, 2, 4).contiguous()  # (3,10,50,32,128)
        t = t.permute(0, 3, 1, 2, 4)

        # 5) 合并
        t = t.reshape(B, num_chunks * repeat_times, head_num, feature_block)  # (3,500,32,128)
        t = t.reshape(B, length, head_num * feature_block)  # (3,500,4096)

        # 索引位置计算 - 使用GPU计算避免CPU到GPU传输
        device = frame.device
        k_values = torch.arange(num_chunks, device=device, dtype=torch.long)  # [0, 1, 2, ..., num_chunks-1]
        g_values = torch.arange(repeat_times, device=device, dtype=torch.long)  # [0, 1, 2, ..., repeat_times-1]
        
        # 使用广播计算所有组合
        k_expanded = k_values.unsqueeze(1)  # [num_chunks, 1]
        g_expanded = g_values.unsqueeze(0)  # [1, repeat_times]
        
        base_values = k_expanded * chunk_length  # [num_chunks, 1]
        idxs_tensor = base_values + g_expanded * F + f  # [num_chunks, repeat_times]
        idxs_tensor = idxs_tensor.flatten()  # 展平为一维 [num_chunks * repeat_times]
        
        # t = t.to('cuda:1')
        # t = t.contiguous().to('cuda:1')
        return t, idxs_tensor  # (3,500,4096), GPU张量索引(500,)
    
    def GetInputTokenLengthFromVideoFile(video_file):
        filename = video_file.split("/")[-1]              # testkv_len_4000.mp4
        token_len = int(filename.replace("testkv_len_", "").replace("testkv_0_", "").replace(".mp4", ""))
        # print("token len*************",token_len)
        return token_len

    def decode_video_to_tensors(self, video_file: str, kv_cache: torch.Tensor,block_id_table: torch.Tensor, st: int,end: int,block_size: int,seq_len: int,gpu_id: int):
        # return []
        Gst.init(None)
        device = torch.device(f"cuda:{gpu_id}")
        token_len = self.chunk_size
        # logger.info(f"DEBUG: kv_cache shape={kv_cache.shape}")
        headnum,headdim = kv_cache.shape[-2],kv_cache.shape[-1]
        frame_counter = {"count": 0}

        def on_frame_probed(pad, info):
            buf = info.get_buffer()
            caps = pad.get_current_caps()
            tensor = buffer_to_image_tensor(buf, caps)  # [n_layers_in_batch, seq_len, 2*headnum, headdim]

            tensor, idxs_tensor = self.reverse_one_frame(
                tensor,
                frame_counter["count"],
                token_len,
                headnum * 2,   # 因为k和v拼在一起
                headdim
            )

            # 将 uint8 类型的 tensor 转换为 float16
            tensor = tensor.to(torch.float16)
            
            tensor = tensor.reshape(tensor.shape[0], tensor.shape[1], headnum * 2, headdim)

            # 处理层范围，防止越界
            # nonlocal end
            # end = min(end, num_layers)
            # num_current_layers = end - st

            js = torch.clamp(idxs_tensor, max=seq_len - 1)  # 确保不越界

            # 遍历当前 batch 的每层
            for local_i, layer_idx in enumerate(range(st, end)):  
                # 取当前层 tensor，形状 [seq_len, 2*headnum, headdim]
                cur_layer_tensor = tensor[local_i]  # [seq_len, 2*headnum, headdim]

                # 将 tensor reshape 成 [2, seq_len, headnum, headdim] 并写入 kv_cache
                # kv_cache 的形状是 [num_layers, 2, num_tokens, num_heads, head_size]
                cur_layer_tensor_reshaped = cur_layer_tensor.reshape(
                    2, cur_layer_tensor.shape[0], headnum, headdim
                )
                # 使用 copy_ 方法避免推理模式下的原地更新限制
                kv_cache[layer_idx, :, js, :, :].copy_(cur_layer_tensor_reshaped)

            frame_counter["count"] += 1
            return Gst.PadProbeReturn.OK

        
        def buffer_to_image_tensor(buf, caps):
            # 避免环路引用
            caps_structure = caps.get_structure(0)
            height, width = caps_structure.get_value('height'), caps_structure.get_value('width')
            is_mapped, map_info = buf.map(Gst.MapFlags.READ)
            if is_mapped:
                try:
                    source_surface = ghetto_nvds_rgb.NvBufSurface(map_info)
                    torch_surface = ghetto_nvds_rgb.NvBufSurface(map_info)
                    dest_tensor = torch.zeros(
                        (torch_surface.surfaceList[0].height, torch_surface.surfaceList[0].width, 3),
                        dtype=torch.uint8,
                        device=device
                    )

                    torch_surface.struct_copy_from(source_surface)
                    torch_surface.surfaceList[0].dataPtr = dest_tensor.data_ptr()
                    torch_surface.mem_copy_from(source_surface)
                finally:
                    buf.unmap(map_info)

                return dest_tensor[:, :, :3]
        
        
        def on_eos(bus, message, loop):
            loop.quit()

        # 创建 GStreamer 管道
        pipeline = Gst.parse_launch(f"""
            filesrc location={video_file} !
            qtdemux !
            queue !
            h265parse !
            queue !
            nvv4l2decoder gpu-id={gpu_id} !
            queue !
            nvvideoconvert gpu-id={gpu_id} !
            queue !
            video/x-raw(memory:NVMM) !
            queue !
            fakesink name=fakesink sync=0 async=0
        """)

        # 设置探针
        fakesink = pipeline.get_by_name("fakesink")
        fakesink_pad = fakesink.get_static_pad("sink")
        fakesink_pad.add_probe(Gst.PadProbeType.BUFFER, on_frame_probed)

        # 事件循环
        main_loop = GObject.MainLoop()
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::eos", on_eos, main_loop)

        pipeline.set_state(Gst.State.PLAYING)
        start_time = time.time()

        try:
            main_loop.run()
        except KeyboardInterrupt:
            pass

        end_time = time.time()
        # 在后台线程中执行状态设置
        null_thread = threading.Thread(target=self.set_pipeline_null, args=(pipeline,))
        null_thread.start()

        print(f"Video decoding took {end_time - start_time:.4f} seconds")

        return []