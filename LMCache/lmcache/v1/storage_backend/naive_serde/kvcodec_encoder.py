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
from lmcache.v1.storage_backend.naive_serde.cachegen_basics import CacheGenConfig
from lmcache.v1.storage_backend.naive_serde.serde import Serializer

logger = init_logger(__name__)


class KVCodecSerializer(Serializer):
    def __init__(self, config: LMCacheEngineConfig, metadata: LMCacheEngineMetadata):
        self.cachegen_config = CacheGenConfig.from_model_name(metadata.model_name)
        self.chunk_size = config.chunk_size
        self.fmt = metadata.fmt
        self.key_bins = self.make_key_bins(self.cachegen_config)
        self.value_bins = self.make_value_bins(self.cachegen_config)

        self.kv_shape = metadata.kv_shape

    def make_key_bins(self, config: CacheGenConfig) -> torch.Tensor:
        ret = torch.zeros(config.nlayers)
        for spec in config.kspecs:
            ret[spec.start_layer : spec.end_layer] = spec.bins
        return ret.cuda()

    def make_value_bins(self, config: CacheGenConfig) -> torch.Tensor:
        ret = torch.zeros(config.nlayers)
        for spec in config.vspecs:
            ret[spec.start_layer : spec.end_layer] = spec.bins
        return ret.cuda()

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
        tensor = memory_obj.tensor.cuda()

        # tensor is [2, num_layers, num_tokens, hidden_size]
        
        videos_bytes = self.encode_function(tensor)
        tensor = tensor.view(*tensor.shape[:-1], self.kv_shape[-2], self.kv_shape[-1])
        # 调试：打印 tensor shape
        logger.info(f"DEBUG ENCODER: tensor.shape = {tensor.shape}")
        logger.info(f"DEBUG ENCODER: num_videos = {len(videos_bytes)}")
        
        # 序列化：创建包含元数据和数据的字节流
        serialized_bytes = self._serialize_videos_with_metadata(videos_bytes, tensor.shape)
        
        result = BytesBufferMemoryObj(serialized_bytes)
        logger.info(f"DEBUG ENCODER: Created BytesBufferMemoryObj with {len(videos_bytes)} videos")
        
        return result
    
    def _serialize_videos_with_metadata(self, videos_bytes: list, tensor_shape: torch.Size) -> bytes:
        """
        将视频 bytes 列表和 tensor shape 序列化为单个 bytes 对象
        
        格式:
        [Header]
        - num_videos (4 bytes)
        - shape[0:5] (5*4=20 bytes)
        - video_lengths[num_videos] (num_videos*4 bytes)
        [Data]
        - video_0_bytes
        - video_1_bytes
        - ...
        """
        import struct
        
        num_videos = len(videos_bytes)
        
        # 构建头部：num_videos + shape (5个int) + 每个视频的长度
        header_format = f"i{'i' * 5}{'i' * num_videos}"  # num_videos + 5 shape dims + num_videos lengths
        video_lengths = [len(vb) for vb in videos_bytes]
        
        header_data = struct.pack(
            header_format,
            num_videos,
            tensor_shape[0],
            tensor_shape[1], 
            tensor_shape[2],
            tensor_shape[3],
            tensor_shape[4],
            *video_lengths
        )
        
        # 拼接头部和所有视频数据
        all_data = [header_data] + videos_bytes
        serialized_bytes = b''.join(all_data)
        
        logger.info(f"Serialized: num_videos={num_videos}, shape={tensor_shape}, "
                   f"video_lengths={video_lengths}, total_size={len(serialized_bytes)} bytes")
        
        return serialized_bytes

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
        return videos_bytes
    
    def reshape(self, tensor,head_num):
        tensor = tensor.permute(1,0,2)
        channel, length, z = tensor.shape  
        print("channel",channel, length, z)
        if channel < 3:
            # 在第一个维度添加一个全0，保证channel为3
            padding_channels = 3 - channel
            zero_padding = torch.zeros(padding_channels, length, z, dtype=tensor.dtype, device=tensor.device)
            tensor = torch.cat([tensor, zero_padding], dim=0)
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
                                    dtype=tensor.dtype, device=tensor.device)
            tensor = torch.cat([tensor, zero_padding], dim=1)
            length = tensor.shape[1]
            chunk_length = length // 10
        
        # 将length维度分为10份，然后在最后一个维度(128)上拼接
        tensor_chunks = tensor.view(batch_size, 10, chunk_length, head_num, feature_dim)
        tensor = tensor_chunks.permute(0, 2, 3, 1, 4)  # (3, chunk_length, head_num, 10, 128)
        tensor = tensor.contiguous().view(batch_size, chunk_length, head_num, 10 * feature_dim)  # (3, chunk_length, head_num, 1280)
        
        # 在head_num维度上进行拼接，直到达到1600
        current_head_dim = head_num
        target_head_dim = 1600
        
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
                                        dtype=tensor.dtype, device=tensor.device)
                tensor = torch.cat([tensor, zero_padding], dim=1)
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
        tensor = tensor.permute(1,2,3,0)
        return tensor
