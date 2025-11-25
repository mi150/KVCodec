# SPDX-License-Identifier: Apache-2.0
# Third Party
import torch
import numpy as np
import os
import subprocess
import tempfile
import uuid
# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.storage_backend.serde.cachegen_encoder import encode_function
from lmcache.utils import _lmcache_nvtx_annotate
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import BytesBufferMemoryObj, MemoryObj
from lmcache.v1.storage_backend.naive_serde.kvcodec_basics import KVCodecConfig
from lmcache.v1.storage_backend.naive_serde.serde import Serializer

logger = init_logger(__name__)


class KVCodecSerializer(Serializer):
    def __init__(self, config: LMCacheEngineConfig, metadata: LMCacheEngineMetadata):
        # import traceback
        # stack = traceback.format_stack()
        # logger.info("init Stack trace:\n" + "".join(stack))
        self.cachegen_config = KVCodecConfig.from_model_name(metadata.model_name)
        self.chunk_size = config.chunk_size
        self.fmt = metadata.fmt
        self.key_bins = self.make_key_bins(self.cachegen_config)
        self.value_bins = self.make_value_bins(self.cachegen_config)
        # self.dummy = config.dummy  # Jinghan: 添加 dummy 参数
        self.dummy = False

        self.kv_shape = metadata.kv_shape
        # 从 kv_shape 中提取 num_heads 和 head_size
        # kv_shape = (num_layer, 2, chunk_size, num_kv_head, head_size)
        self.num_heads = metadata.kv_shape[3]
        self.head_size = metadata.kv_shape[4]
        logger.info(f"KVCodecSerializer: num_heads={self.num_heads}, head_size={self.head_size}")

    def make_key_bins(self, config: KVCodecConfig) -> torch.Tensor:
        ret = torch.zeros(config.nlayers)
        for spec in config.kspecs:
            ret[spec.start_layer : spec.end_layer] = spec.bins
        # return ret.cuda()
        return ret  # Jinghan: 保持在 CPU 上

    def make_value_bins(self, config: KVCodecConfig) -> torch.Tensor:
        ret = torch.zeros(config.nlayers)
        for spec in config.vspecs:
            ret[spec.start_layer : spec.end_layer] = spec.bins
        # return ret.cuda()
        return ret  # Jinghan:保持在 CPU 上

    # TODO(Jiayi): A lot of memory copies can be avoided in this function.
    @_lmcache_nvtx_annotate
    def serialize(self, memory_obj: MemoryObj) -> BytesBufferMemoryObj:
        """
        Serialize a KV_2LTD MemoryObj to CACHEGEN_BINARY MemoryObj.

        Input:
            memory_obj: the memory object to be serialized.

        Returns:
            MemoryObj: the serialized binary memory object.
        """

        # TODO(Jiayi): please avoid this copy by directly performing
        # serialization inside gpu connector.
        assert memory_obj.tensor is not None
        # tensor = memory_obj.tensor.cuda()
        tensor = memory_obj.tensor.cpu()  # Jinghan: 移到 CPU 而不是 CUDA

        # tensor is [2, num_layers, num_tokens, hidden_size]
        
        # 在编码之前先进行量化
        logger.info(f"Starting quantization: tensor.shape = {tensor.shape}")
        
        # 分离 key 和 value tensors
        # tensor[0] 是 key tensors: [num_layers, num_tokens, hidden_size]
        # tensor[1] 是 value tensors: [num_layers, num_tokens, hidden_size]
        key_tensors = [tensor[0, layer, :, :] for layer in range(tensor.shape[1])]
        value_tensors = [tensor[1, layer, :, :] for layer in range(tensor.shape[1])]
        
        # 执行量化
        combined_max_key, combined_max_value = self.quantize(key_tensors, value_tensors)
        
        # 重新组合量化后的 int8 tensors（而不是 max tensors）
        # self.quantized_key/value 是字典，key 是 layer index，value 是量化后的 int8 tensor
        num_layers = len(self.quantized_key)
        
        # 将量化后的 tensors 堆叠成原始格式
        quantized_key_list = [self.quantized_key[layer] for layer in range(num_layers)]
        quantized_value_list = [self.quantized_value[layer] for layer in range(num_layers)]
        
        stacked_key = torch.stack(quantized_key_list, dim=0)  # [num_layers, num_tokens, hidden_size]
        stacked_value = torch.stack(quantized_value_list, dim=0)  # [num_layers, num_tokens, hidden_size]
        
        # 重新组合成 [2, num_layers, num_tokens, hidden_size]
        quantized_tensor = torch.stack([stacked_key, stacked_value], dim=0)
        logger.info(f"Quantized tensor shape: {quantized_tensor.shape}, dtype: {quantized_tensor.dtype}")
        
        # 将 int8 转换为 uint8 以适配视频编码（0-255 范围）
        # 当前值经过偏移后大部分在 [0, bins-1] 范围内
        # 需要扩展到 [0, 255] 范围以充分利用 uint8 的动态范围
        quantized_tensor_uint8 = quantized_tensor.to(torch.uint8)
        logger.info(f"Converted to uint8: min={quantized_tensor_uint8.min().item()}, "
                   f"max={quantized_tensor_uint8.max().item()}")
        
        # 使用量化后的 uint8 tensor 进行编码
        # videos_bytes = self.encode_function(quantized_tensor_uint8)
        if self.dummy: # Jinghan: 使用 dummy 模式
            videos_bytes = self._get_preencoded_videos(quantized_tensor_uint8.shape[2])
        else:
            videos_bytes = self.encode_function(quantized_tensor_uint8)
        
        tensor = tensor.view(*tensor.shape[:-1], self.kv_shape[-2], self.kv_shape[-1])
        # 调试：打印 tensor shape
        logger.info(f"DEBUG ENCODER: tensor.shape = {tensor.shape}")
        logger.info(f"DEBUG ENCODER: num_videos = {len(videos_bytes)}")
        logger.info(f"DEBUG ENCODER: max_key.shape = {combined_max_key.shape}, "
                   f"max_value.shape = {combined_max_value.shape}")
        
        # 序列化：创建包含元数据、max tensors 和数据的字节流
        serialized_bytes = self._serialize_videos_with_metadata(
            videos_bytes, 
            tensor.shape, 
            combined_max_key, 
            combined_max_value
        )
        
        result = BytesBufferMemoryObj(serialized_bytes)
        logger.info(f"DEBUG ENCODER: Created BytesBufferMemoryObj with {len(videos_bytes)} videos")
        
        # Liang: 清空中间 tensor，释放内存
        del tensor, key_tensors, value_tensors, quantized_tensor, quantized_tensor_uint8
        del combined_max_key, combined_max_value
        del quantized_key_list, quantized_value_list
        del stacked_key, stacked_value
        # torch.cuda.empty_cache()  # Jinghan: 不需要清空 CUDA 缓存
        
        return result
    
    def _serialize_videos_with_metadata(
        self, 
        videos_bytes: list, 
        tensor_shape: torch.Size,
        max_key_tensor: torch.Tensor,
        max_value_tensor: torch.Tensor
    ) -> bytes:
        """
        将视频 bytes 列表、tensor shape 和 max tensors 序列化为单个 bytes 对象
        
        格式:
        [Header]
        - num_videos (4 bytes)
        - shape[0:5] (5*4=20 bytes)
        - video_lengths[num_videos] (num_videos*4 bytes)
        - max_key_size (4 bytes)
        - max_value_size (4 bytes)
        [Data]
        - max_key_bytes (fp16 格式, shape [num_layers])
        - max_value_bytes (fp16 格式, shape [num_layers])
        - video_0_bytes
        - video_1_bytes
        - ...
        """
        import struct
        
        num_videos = len(videos_bytes)
        
        # 序列化 max tensors 为 fp16 bytes
        # max_key_tensor 和 max_value_tensor 现在是 [num_layers] 的标量向量
        max_key_fp16 = max_key_tensor.cpu().to(torch.float16)
        max_value_fp16 = max_value_tensor.cpu().to(torch.float16)
        max_key_bytes = max_key_fp16.numpy().tobytes()
        max_value_bytes = max_value_fp16.numpy().tobytes()
        max_key_size = len(max_key_bytes)
        max_value_size = len(max_value_bytes)
        
        # 构建头部：num_videos + shape (5个int) + 每个视频的长度 + max tensor sizes
        header_format = f"i{'i' * 5}{'i' * num_videos}ii"  # 添加了 2 个 int 用于 max tensor sizes
        video_lengths = [len(vb) for vb in videos_bytes]
        
        header_data = struct.pack(
            header_format,
            num_videos,
            tensor_shape[0],
            tensor_shape[1], 
            tensor_shape[2],
            tensor_shape[3],
            tensor_shape[4],
            *video_lengths,
            max_key_size,
            max_value_size
        )
        
        # 拼接头部、max tensors 和所有视频数据
        all_data = [header_data, max_key_bytes, max_value_bytes] + videos_bytes
        serialized_bytes = b''.join(all_data)
        
        logger.info(f"Serialized: num_videos={num_videos}, shape={tensor_shape}, "
                   f"video_lengths={video_lengths}, "
                   f"max_key_size={max_key_size} bytes (fp16, {max_key_size//2} layers), "
                   f"max_value_size={max_value_size} bytes (fp16, {max_value_size//2} layers), "
                   f"total_size={len(serialized_bytes)} bytes")
        
        return serialized_bytes

    def _get_preencoded_videos(self, seq_len: int) -> list:
        # Jinghan: 根据输入长度返回预编码的视频字节流
        
        logger.info(f"DUMMY MODE: Using preencoded videos for seq_len={seq_len}")
        video_path = ''
        # 基于序列长度的 switch 逻辑
        if seq_len <= 10000:
            video_path = "path/to/preencoded_video_10000.mp4"
        elif seq_len <= 20000:
            video_path = "path/to/preencoded_video_20000.mp4"
        elif seq_len <= 40000:
            video_path = "path/to/preencoded_video_40000.mp4"
        elif seq_len <= 80000:
            video_path = "path/to/preencoded_video_80000.mp4"
        else:
            # 默认使用最大长度的预编码视频
            logger.warning(f"DUMMY MODE: Unsupported seq_len={seq_len}, using default 80000")
            video_path = "path/to/preencoded_video_80000.mp4"
        with open(video_path, 'rb') as f:
            video_bytes = f.read()
        return video_bytes

    def compress_tensor_to_h265_lossless(self, tensor, output_video_path, layer, fps=32, qp=0):
        
        # 检查张量的形状
        if len(tensor.shape) != 4 or tensor.shape[-1] != 3:
            raise ValueError(
                "张量的形状应为 (num_frames, height, width, 3)，最后一个维度应为3表示RGB通道。"
            )

        num_frames, height, width, _ = tensor.shape

        print("tensor.shape",tensor.shape)
        frames_np = tensor.cpu().numpy().astype(np.uint8)

        # 将所有帧数据准备好
        all_frames_bytes = b''.join([frame.tobytes() for frame in frames_np])
    
        # 使用 communicate 方法一次性传输数据，并捕获错误信息
        process = subprocess.Popen(
            [
                'ffmpeg',
                '-y',  # 覆盖输出文件
                '-f', 'rawvideo',  # 指定输入格式为原始视频
                '-vcodec', 'rawvideo',  # 输入编解码器
                '-pix_fmt', 'rgb24',  # 输入像素格式
                '-s', f'{width}x{height}',  # 帧大小
                '-r', str(fps),  # 帧率
                '-i', 'pipe:0',  # 从标准输入读取数据
                '-an',  # 无音频
                '-c:v', 'libx265',  # 输出编解码器使用硬件加速的 HEVC 编码器
                "-x265-params",
                "lossless=1",  # 使用无损压缩
                output_video_path
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        
        # 使用 communicate 一次性传输所有数据
        stdout_data, stderr_data = process.communicate(input=all_frames_bytes)
        
        if process.returncode != 0:
            error_msg = stderr_data.decode('utf-8', errors='ignore')
            raise RuntimeError(f"FFmpeg 编码失败 (返回码: {process.returncode}):\n{error_msg}")
        print(f"视频压缩完成，压缩后的视频保存为 {output_video_path}")
        # Read the encoded mp4 file and convert to bytes
        with open(output_video_path, 'rb') as f:
            video_bytes = f.read()
        return video_bytes

    def encode_function(self, tensor: torch.Tensor):
        """
        Given the path to the original key value cache, encode the KV cache
        Fields:
        - path_to_original_kv: the path to the original key value cache (Tuples)
        - quantization_config: the path to the quantization config
        - CHUNK_SIZE: the chunk size to encode, NEEDS to be multiples of 20!!!
        - output_path: the path to the output file
        """
        # tensor is [2, num_layers, num_tokens, hidden_size]
        videos_bytes = list()
        # Create a temporary file with .mp4 extension
        temp_dir = tempfile.gettempdir()
        random_filename = f"kvcodec_output_{uuid.uuid4().hex}.mp4"
        output_video_path = os.path.join(temp_dir, random_filename)
        tensor = tensor.permute(0, 2, 1, 3)
        # tensor is [2, num_tokens, num_layers, hidden_size]
        encode_h264_k = tensor[0, :, :, :]
        encode_h264_v = tensor[1, :, :, :]
        # encode_h264_k is [num_tokens, num_layers, hidden_size]
        for i in range((encode_h264_k.shape[1] + 2) // 3):
            print(encode_h264_k.shape)
            test_k = self.reshape(encode_h264_k[:,i*3:(i+1)*3,:], tensor.shape[-1]//128)
            test_v = self.reshape(encode_h264_v[:,i*3:(i+1)*3,:], tensor.shape[-1]//128)
            test_kv = torch.cat((test_k, test_v), dim=0)
            videos_bytes.append(self.compress_tensor_to_h265_lossless(test_kv, output_video_path, tensor.shape[-2]))
            
            # Liang: 清空循环中的中间tensor，释放GPU内存
            del test_k, test_v, test_kv
        
        # Liang: 清空所有中间cuda tensor
        del tensor, encode_h264_k, encode_h264_v
        # torch.cuda.empty_cache()  # Jinghan: 不需要清空 CUDA 缓存
        
        return videos_bytes
    
    def reshape(self, tensor,head_num):
        tensor = tensor.permute(1,0,2)
        channel, length, z = tensor.shape  
        print("channel",channel, length, z)
        if channel < 3:
            # 在第一个维度添加一个全0，保证channel为3
            padding_channels = 3 - channel
            zero_padding = torch.zeros(padding_channels, length, z, dtype=tensor.dtype)  # Jinghan: 使用 CPU
            tensor = torch.cat([tensor, zero_padding], dim=0)
            # Liang: 清空padding tensor
            del zero_padding
            channel = 3
        tensor = tensor.view(3, length, head_num, 128)
        # 将tensor重新排列：先在length维度分为10份，在128维度拼接
        batch_size, length, head_num, feature_dim = tensor.shape  # (3, length, head_num, 128)
        
        # 计算每份的长度
        chunk_length = length // 10
        remainder = length % 10
        
        # 如果不能整除，需要补零
        if remainder != 0:
            padding_length = 10 - remainder
            zero_padding = torch.zeros(batch_size, padding_length, head_num, feature_dim, 
                                    dtype=tensor.dtype)  # Jinghan: 使用 CPU
            tensor = torch.cat([tensor, zero_padding], dim=1)
            # Liang: 清空padding tensor
            del zero_padding
            length = tensor.shape[1]
            chunk_length = length // 10
        
        # 将length维度分为10份，然后在最后一个维度(128)上拼接
        tensor_chunks = tensor.view(batch_size, 10, chunk_length, head_num, feature_dim)
        tensor = tensor_chunks.permute(0, 2, 3, 1, 4)  # (3, chunk_length, head_num, 10, 128)
        tensor = tensor.contiguous().view(batch_size, chunk_length, head_num, 10 * feature_dim)  # (3, chunk_length, head_num, 1280)
        
        # 在head_num维度上进行拼接，直到达到目标维度
        # 动态调整 target_head_dim 以适应不同的 head_num（特别是 TP 模式）
        current_head_dim = head_num
        
        # 限制 repeat_times 的最大值以避免数值问题
        # - head_num=32: target=1600 (repeat 50 times)
        # - head_num=8:  target=1600 (repeat 200 times) 
        # - head_num=2:  target=400  (repeat 200 times) <- 修正
        MAX_REPEAT_TIMES = 200
        if current_head_dim >= 8:
            target_head_dim = 1600  # 保持原有行为
        else:
            target_head_dim = current_head_dim * MAX_REPEAT_TIMES
        
        logger.info(f"reshape: head_num={head_num}, current_head_dim={current_head_dim}, "
                   f"target_head_dim={target_head_dim}, tensor.shape={tensor.shape}")
        
        if current_head_dim < target_head_dim:
            # 计算需要重复的次数
            repeat_times = target_head_dim // current_head_dim
            remainder_heads = target_head_dim % current_head_dim
            
            # 从length/10的维度切分成repeat_times个
            chunk_length_per_repeat = tensor.shape[1] // repeat_times if repeat_times > 0 else tensor.shape[1]
            remainder_length = tensor.shape[1] % repeat_times if repeat_times > 0 else 0
            
            # 如果无法被repeat_times整除，需要补零
            if remainder_length != 0:
                padding_length = repeat_times - remainder_length
                zero_padding = torch.zeros(tensor.shape[0], padding_length, tensor.shape[2], tensor.shape[3], 
                                        dtype=tensor.dtype)  # Jinghan: 使用 CPU
                tensor = torch.cat([tensor, zero_padding], dim=1)
                # Liang: 清空padding tensor
                del zero_padding
                chunk_length_per_repeat = tensor.shape[1] // repeat_times
            
            repeated_parts = []
            for i in range(repeat_times):
                start_idx = i * chunk_length_per_repeat
                end_idx = (i + 1) * chunk_length_per_repeat
                repeated_parts.append(tensor[:, start_idx:end_idx, :, :])
            
            # 处理剩余的头数
            if remainder_heads > 0:
                # 取最后一个切片的前remainder_heads个头
                last_chunk = repeated_parts[-1] if repeated_parts else tensor
                repeated_parts.append(last_chunk[:, :, :remainder_heads, :])
            
            # 在head_num维度拼接
            if repeated_parts:
                tensor = torch.cat(repeated_parts, dim=2)
                # Liang: 清空repeated_parts列表中的中间tensor
                del repeated_parts
        
        # Liang: 清空tensor_chunks（如果还存在的话）
        if 'tensor_chunks' in locals():
            del tensor_chunks
        
        tensor = tensor.permute(1,2,3,0)
        return tensor

    def quantize(self, key_tensor, value_tensor):
        """
        Quantize the key and value tensors using QuantizationSpec configuration
        
        Args:
            key_tensor: List or tensor of key tensors for each layer
            value_tensor: List or tensor of value tensors for each layer
        
        Returns:
            Tuple of (combined_tensor_key, combined_tensor_value)
        """
        quantized_key = {}
        max_tensors_key = {}
        quantized_value = {}
        max_tensors_value = {}
        
        # Quantize key tensors
        for layer in range(len(key_tensor)):
            # 从 self.key_bins 获取当前层的量化 bins 数
            bins = int(self.key_bins[layer].item())
            # logger.info(f"Quantizing key tensor for layer {layer} with bins {bins}")
            # 量化
            tmp = self._torch_quant_source(key_tensor[layer].float(), bins)
            quantized_key[layer] = tmp[0] + bins // 2 - 1
            max_tensors_key[layer] = tmp[1]
        
        tensor_list_key = [max_tensors_key[key] for key in max_tensors_key]
        combined_tensor_key = torch.stack(tensor_list_key)

        # Quantize value tensors
        for layer in range(len(value_tensor)):
            # 从 self.value_bins 获取当前层的量化 bins 数
            bins = int(self.value_bins[layer].item())
            
            # 量化
            tmp = self._torch_quant_source(value_tensor[layer].float(), bins)
            quantized_value[layer] = tmp[0] + bins // 2 - 1
            max_tensors_value[layer] = tmp[1]
            
        tensor_list_value = [max_tensors_value[key] for key in max_tensors_value]
        combined_tensor_value = torch.stack(tensor_list_value)
        
        # 保存量化结果以供后续使用
        self.quantized_key = quantized_key
        self.max_tensors_key = max_tensors_key
        self.quantized_value = quantized_value
        self.max_tensors_value = max_tensors_value
        
        return combined_tensor_key, combined_tensor_value
    
    def _torch_quant_source(self, qA, bins):
        """
        Quantize a tensor using the specified number of bins
        
        Args:
            qA: Input tensor to quantize
            bins: Number of quantization bins
        
        Returns:
            Tuple of (quantized_tensor, max_tensor)
        """
        MAX = bins // 2 - 1
        C = MAX
        # 使用全局最大值而不是per-token最大值，减少需要存储的shape
        max_tensor = torch.amax(torch.abs(qA))  # 标量值，shape为 []
        quantized_tensor = torch.round(qA * (C / max_tensor)).to(torch.int8)
        
        return quantized_tensor, max_tensor