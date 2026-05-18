# SPDX-License-Identifier: Apache-2.0
# Third Party
import torch
import numpy as np
import os
import subprocess
import tempfile
import uuid
import time
import lz4.frame
from concurrent.futures import ThreadPoolExecutor, as_completed
# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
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
        self.model_name = metadata.model_name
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
    def serialize(self, memory_obj: MemoryObj):
        """
        Serialize a KV_2LTD MemoryObj to multiple layer-wise CACHEGEN_BINARY MemoryObjs.

        Input:
            memory_obj: the memory object to be serialized.

        Returns:
            List[BytesBufferMemoryObj]: list of serialized binary memory objects, one per layer.
        """

        # TODO(Jiayi): please avoid this copy by directly performing
        # serialization inside gpu connector.
        assert memory_obj.tensor is not None
        # tensor = memory_obj.tensor.cuda()
        tensor = memory_obj.tensor.cpu()  # Jinghan: 移到 CPU 而不是 CUDA

        # tensor is [2, num_layers, num_tokens, hidden_size]

        # Ablation: bypass compression, transmit raw FP16 tensors
        if os.environ.get("ABLATION_NO_COMPRESSION", "0") == "1":
            return self._serialize_raw_fp16(tensor)
        if os.environ.get("BASELINE_SHADOWSERVE", "0") == "1":
            return self._serialize_shadowserve(tensor)
        if os.environ.get("BASELINE_LLM265", "0") == "1":
            return self._serialize_llm265(tensor)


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
        reshape_params = None
        if self.dummy: # Jinghan: 使用 dummy 模式
            videos_bytes = self._get_preencoded_videos(quantized_tensor_uint8.shape[2])
            # dummy模式下创建默认的reshape参数
            reshape_params = {
                'original_length': quantized_tensor_uint8.shape[2],
                'head_num': self.kv_shape[-2],
                'head_repeat_times': -1,
                'height_repeat_times': 5,
                'chunk_length': 0,
                'target_group_dim': 800,
                'repeat_times': 100,
                'chunk_length_per_repeat': 0,
                'padded_length_in_hr': 0,
                'padded_length_in_repeat': 0
            }
        else:
            videos_bytes, reshape_params = self.encode_function(quantized_tensor_uint8)
        
        tensor = tensor.view(*tensor.shape[:-1], self.kv_shape[-2], self.kv_shape[-1])
        # 调试：打印 tensor shape
        logger.info(f"DEBUG ENCODER: tensor.shape = {tensor.shape}")
        logger.info(f"DEBUG ENCODER: num_videos = {len(videos_bytes)}")
        logger.info(f"DEBUG ENCODER: max_key.shape = {combined_max_key.shape}, "
                   f"max_value.shape = {combined_max_value.shape}")
        
        # 分层序列化：为每个layer创建单独的BytesBufferMemoryObj
        num_chunks = len(videos_bytes)
        layer_objs = []
        
        for layer_idx in range(num_chunks):
            # 为每一层创建单独的max tensors（只包含该层的max值）
            layer_max_key = combined_max_key[layer_idx:layer_idx+1]  # 保持维度
            layer_max_value = combined_max_value[layer_idx:layer_idx+1]
            
            # 序列化单个layer的数据
            serialized_bytes = self._serialize_videos_with_metadata(
                    [videos_bytes[layer_idx]],  # 单个video
                tensor.shape, 
                    layer_max_key, 
                    layer_max_value,
                reshape_params
            )
                
            layer_obj = BytesBufferMemoryObj(serialized_bytes)
            layer_objs.append(layer_obj)
        
        logger.info(f"DEBUG ENCODER: Created {len(layer_objs)} layer-wise BytesBufferMemoryObjs")
        
        # Liang: 清空中间 tensor，释放内存
        del tensor, key_tensors, value_tensors, quantized_tensor, quantized_tensor_uint8
        del combined_max_key, combined_max_value
        del quantized_key_list, quantized_value_list
        del stacked_key, stacked_value
        # torch.cuda.empty_cache()  # Jinghan: 不需要清空 CUDA 缓存
        
        return layer_objs
    
    def _serialize_raw_fp16(self, tensor: torch.Tensor):
        """Ablation mode: serialize raw FP16 tensor without compression.

        Binary format per layer chunk (3 layers):
        [magic=0xAB1A0001 (4 bytes)] [num_layers_in_chunk (4 bytes)]
        [shape: 5 ints (20 bytes)] [tensor_bytes]
        """
        import struct

        num_layers = tensor.shape[1]
        layers_per_chunk = 3
        num_chunks = (num_layers + layers_per_chunk - 1) // layers_per_chunk

        tensor_5d = tensor.view(*tensor.shape[:-1], self.kv_shape[-2], self.kv_shape[-1])
        # tensor_5d: [2, num_layers, num_tokens, num_heads, head_size]

        layer_objs = []
        for chunk_idx in range(num_chunks):
            st = chunk_idx * layers_per_chunk
            ed = min(st + layers_per_chunk, num_layers)
            chunk_tensor = tensor_5d[:, st:ed, :, :, :].contiguous().to(torch.float16)
            raw_bytes = chunk_tensor.numpy().tobytes()

            header = struct.pack(
                'Ii5i',
                0xAB1A0001,  # magic number to identify raw FP16 format
                ed - st,
                tensor_5d.shape[0], tensor_5d.shape[1],
                tensor_5d.shape[2], tensor_5d.shape[3], tensor_5d.shape[4],
            )
            serialized = header + raw_bytes
            layer_objs.append(BytesBufferMemoryObj(serialized))

        logger.info(f"[ABLATION] Raw FP16 serialize: {num_chunks} chunks, "
                   f"tensor shape {tensor_5d.shape}")
        del tensor_5d
        return layer_objs

    def _serialize_videos_with_metadata(
        self, 
        videos_bytes: list, 
        tensor_shape: torch.Size,
        max_key_tensor: torch.Tensor,
        max_value_tensor: torch.Tensor,
        reshape_params: dict
    ) -> bytes:
        """
        将视频 bytes 列表、tensor shape、max tensors 和 reshape参数序列化为单个 bytes 对象
        
        格式:
        [Header]
        - num_videos (4 bytes)
        - shape[0:5] (5*4=20 bytes)
        - video_lengths[num_videos] (num_videos*4 bytes)
        - max_key_size (4 bytes)
        - max_value_size (4 bytes)
        - reshape_params (10*4=40 bytes): 10个int32参数
        [Data]
        - max_key_bytes (fp16 格式, shape [num_layers])
        - max_value_bytes (fp16 格式, shape [num_layers])
        - video_0_bytes
        - video_1_bytes
        - ...
        """
        import struct
        
        num_videos = len(videos_bytes)
        
        # 序列化 max tensors 为 bytes
        if max_key_tensor.numel() > 0:
            # 保持原始 dtype，不转换为 fp16
            max_key_bytes = max_key_tensor.cpu().numpy().tobytes()
        else:
            max_key_bytes = b''
        
        if max_value_tensor.numel() > 0:
            max_value_bytes = max_value_tensor.cpu().numpy().tobytes()
        else:
            max_value_bytes = b''
            
        max_key_size = len(max_key_bytes)
        max_value_size = len(max_value_bytes)
        
        # 构建头部：num_videos + shape (5个int) + 每个视频的长度 + max tensor sizes + reshape_params (10个int)
        header_format = f"i{'i' * 5}{'i' * num_videos}ii{'i' * 10}"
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
            max_value_size,
            reshape_params['original_length'],
            reshape_params['head_num'],
            reshape_params['head_repeat_times'],
            reshape_params['height_repeat_times'],
            reshape_params['chunk_length'],
            reshape_params['target_group_dim'],
            reshape_params['repeat_times'],
            reshape_params['chunk_length_per_repeat'],
            reshape_params['padded_length_in_hr'],
            reshape_params['padded_length_in_repeat']
        )
        
        # 拼接头部、max tensors 和所有视频数据
        all_data = [header_data, max_key_bytes, max_value_bytes] + videos_bytes
        serialized_bytes = b''.join(all_data)
        
        logger.info(f"Serialized: num_videos={num_videos}, shape={tensor_shape}, "
                   f"video_lengths={video_lengths}, "
                   f"max_key_size={max_key_size} bytes, "
                   f"max_value_size={max_value_size} bytes, "
                   f"reshape_params={reshape_params}, "
                   f"total_size={len(serialized_bytes)/1024/1024/1024:.3f} GB")
        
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

        frames_np = tensor.cpu().numpy().astype(np.uint8)

        # 将所有帧数据准备好
        all_frames_bytes = b''.join([frame.tobytes() for frame in frames_np])
    
        # 使用 communicate 方法一次性传输数据，并捕获错误信息
        process = subprocess.Popen(
            [
                'ffmpeg',
                '-y',
                '-f', 'rawvideo',
                '-vcodec', 'rawvideo',
                '-pix_fmt', 'rgb24',
                '-s', f'{width}x{height}',  # 原始分辨率
                '-r', str(fps),
                '-i', 'pipe:0',
                '-an',
                
                # --- 关键修改 1: 像素格式 ---
                # 必须使用 yuv444p 或 gbrp 来承载无损 RGB 数据
                # 否则 rgb24 -> yuv420p 的转换本身就是有损的！
                '-pix_fmt', 'yuv444p', 
                
                '-c:v', 'libx265',
                '-x265-params', 
                (
                    'lossless=1:'      # 保持无损
                    # 'bframes=0:'       # 禁用B帧 (极大降低延迟)
                    # 'ref=1:'           # 仅参考1帧 (降低显存带宽)
                    'no-sao=1:'        # 关闭SAO滤波 (减少计算)
                    'no-deblock=1:'    # 关闭去块滤波 (减少计算)
                    'wpp=1:'           # 确保并行处理开启
                ),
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
        # Read the encoded mp4 file and convert to bytes
        with open(output_video_path, 'rb') as f:
            video_bytes = f.read()
        return video_bytes

    def _encode_single_chunk(self, encode_h264_k_chunk, encode_h264_v_chunk, head_num, layer_idx, temp_dir, chunk_idx, resolution=None):
        """
        编码单个chunk的辅助函数，用于多线程并发执行
        
        参数:
        - encode_h264_k_chunk: key的chunk数据
        - encode_h264_v_chunk: value的chunk数据
        - head_num: head数量
        - layer_idx: layer索引（用于日志）
        - temp_dir: 临时文件目录
        - chunk_idx: chunk索引（用于生成唯一文件名）
        
        返回:
        - (chunk_idx, video_bytes, reshape_params): chunk索引、编码后的字节数据和reshape参数
        """
        try:
            # 为每个chunk生成独立的输出文件路径，避免并发写入冲突
            random_filename = f"kvcodec_output_{uuid.uuid4().hex}_chunk_{chunk_idx}.mp4"
            output_video_path = os.path.join(temp_dir, random_filename)
            # output_video_path_lossless = os.path.join("/data/miliang/vllm-10.2/LMCache/examples/cachegen", "lossless_origin.mp4")
            # Reshape key和value
            test_k, reshape_params_k = self.reshape(encode_h264_k_chunk, head_num)
            test_v, reshape_params_v = self.reshape(encode_h264_v_chunk, head_num)
            # 两者的reshape参数应该一致，使用k的参数
            test_kv = torch.cat((test_k, test_v), dim=0)
            
            # 编码
            video_bytes = self.compress_tensor_to_h265_lossless(test_kv, output_video_path, layer_idx)
            
            # 清理中间tensor
            del test_k, test_v, test_kv
            
            # 删除临时文件
            try:
                if os.path.exists(output_video_path):
                    os.remove(output_video_path)
            except Exception as e:
                logger.warning(f"删除临时文件失败 {output_video_path}: {e}")
            
            return (chunk_idx, video_bytes, reshape_params_k)
        except Exception as e:
            logger.error(f"编码chunk {chunk_idx}失败: {e}")
            raise

    def encode_function(self, tensor: torch.Tensor, max_workers=None, resolution=None):
        """
        Given the path to the original key value cache, encode the KV cache
        Fields:
        - path_to_original_kv: the path to the original key value cache (Tuples)
        - quantization_config: the path to the quantization config
        - CHUNK_SIZE: the chunk size to encode, NEEDS to be multiples of 20!!!
        - output_path: the path to the output file
        - max_workers: 线程池最大工作线程数，默认为None（使用默认值）
        """
        # tensor is [2, num_layers, num_tokens, hidden_size]
        tensor = tensor.permute(0, 2, 1, 3)
        # tensor is [2, num_tokens, num_layers, hidden_size]
        encode_h264_k = tensor[0, :, :, :]
        encode_h264_v = tensor[1, :, :, :]
        # encode_h264_k is [num_tokens, num_layers, hidden_size]
        
        num_chunks = (encode_h264_k.shape[1] + 2) // 3
        head_num = tensor.shape[-1] // 128
        layer_idx = tensor.shape[-2]
        
        logger.info(f"开始编码，共{num_chunks}个chunks，head_num={head_num}")
        t1 = time.perf_counter()
        # Create a temporary directory for output files
        temp_dir = tempfile.gettempdir()
        
        # 准备所有chunk的数据（在CPU上，避免多线程访问GPU tensor的问题）
        chunks_data = []
        for i in range(num_chunks):
            k_chunk = encode_h264_k[:, i*3:(i+1)*3, :].clone().cpu()
            v_chunk = encode_h264_v[:, i*3:(i+1)*3, :].clone().cpu()
            chunks_data.append((k_chunk, v_chunk, i))
        # 清理原始tensor
        del tensor, encode_h264_k, encode_h264_v
        
        # 使用线程池并发编码
        videos_bytes = [None] * num_chunks  # 预分配列表以保持顺序
        
        # 如果没有指定max_workers，使用默认值（通常是CPU核心数）
        if max_workers is None:
            max_workers = min(num_chunks, 3)
        
        logger.info(f"使用线程池并发编码，线程数={max_workers}")
        
        reshape_params = None  # 保存reshape参数（所有chunk应该一致）
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_chunk = {
                executor.submit(
                    self._encode_single_chunk,
                    k_chunk, v_chunk, head_num, layer_idx, temp_dir, chunk_idx
                ): chunk_idx
                for k_chunk, v_chunk, chunk_idx in chunks_data
            }
            
            # 收集结果
            completed = 0
            for future in as_completed(future_to_chunk):
                chunk_idx = future_to_chunk[future]
                try:
                    result_chunk_idx, video_bytes, chunk_reshape_params = future.result()
                    videos_bytes[result_chunk_idx] = video_bytes
                    if reshape_params is None:
                        reshape_params = chunk_reshape_params
                    completed += 1
                    if completed % max(1, num_chunks // 10) == 0:
                        logger.info(f"编码进度: {completed}/{num_chunks} chunks完成")
                except Exception as e:
                    logger.error(f"Chunk {chunk_idx}编码失败: {e}")
                    raise
        
        logger.info(f"所有{num_chunks}个chunks编码完成")
        t2 = time.perf_counter()
        logger.info(f"Encode function takes {(t2 - t1) * 1000:.6f} msec")
        return videos_bytes, reshape_params
    
    def reshape(self, tensor, head_num, resolution=None):
        """
        Reshape tensor for video encoding
        返回: (reshaped_tensor, reshape_params_dict)
        """
        tensor = tensor.permute(1,0,2)
        channel, original_length, z = tensor.shape  
        
        if channel < 3:
            # 在第一个维度添加一个全0，保证channel为3
            padding_channels = 3 - channel
            zero_padding = torch.zeros(padding_channels, original_length, z, dtype=tensor.dtype)
            tensor = torch.cat([tensor, zero_padding], dim=0)
            del zero_padding
            channel = 3
        
        logger.info(f"DEBUG ENCODER: head_num = {head_num}")
        tensor = tensor.view(3, original_length, head_num, 128)
        
        if head_num == 4:  # Liang: head_num小于8，tp模式下，需要用dim补充head num
            head_repeat_times = 16 // head_num if 'llama' in self.model_name else 8 // head_num
            # 将dim维度分为head_repeat_times份，然后在head num维度上拼接
            tensor = tensor.view(3, original_length, head_num, head_repeat_times, 128//head_repeat_times)
            tensor = tensor.view(3, original_length, head_num * head_repeat_times, 128//head_repeat_times)
            height_repeat_times = 40
        elif head_num == 2:  # Liang: head_num小于8，tp模式下，需要用dim补充head num
            head_repeat_times = 16 // head_num if 'llama' in self.model_name else 8 // head_num
            # 将dim维度分为head_repeat_times份，然后在head num维度上拼接
            tensor = tensor.view(3, original_length, head_num, head_repeat_times, 128//head_repeat_times)
            tensor = tensor.view(3, original_length, head_num * head_repeat_times, 128//head_repeat_times)
            height_repeat_times = 80
        else:
            head_repeat_times = -1  # 标记为不使用
            tensor = tensor.view(3, original_length, head_num//8, 8, 128)
            tensor = tensor.permute(0, 1, 3, 2, 4)
            tensor = tensor.contiguous().view(3, original_length, 8, 128*head_num//8)
            height_repeat_times = 5 if head_num == 8 else 2
        
        # 将tensor重新排列：在length维度分为height_repeat_times份，在feature_dim维度拼接
        batch_size, length, num_groups, feature_dim = tensor.shape
        logger.info(f"DEBUG ENCODER: tensor.shape = {tensor.shape}")
        
        # 计算每份的长度
        chunk_length = length // height_repeat_times
        remainder = length % height_repeat_times
        
        # 记录是否进行了padding
        padded_length_in_hr = 0
        if remainder != 0:
            padding_length = height_repeat_times - remainder
            zero_padding = torch.zeros(batch_size, padding_length, num_groups, feature_dim, 
                                    dtype=tensor.dtype)
            tensor = torch.cat([tensor, zero_padding], dim=1)
            del zero_padding
            padded_length_in_hr = padding_length
            length = tensor.shape[1]
            chunk_length = length // height_repeat_times
        
        # 将length维度分为height_repeat_times份，然后在最后一个维度上拼接
        tensor_chunks = tensor.view(batch_size, height_repeat_times, chunk_length, num_groups, feature_dim)
        tensor = tensor_chunks.permute(0, 2, 3, 1, 4)
        tensor = tensor.contiguous().view(batch_size, chunk_length, num_groups, height_repeat_times * feature_dim)
        
        # 在num_groups维度上进行拼接，直到达到目标维度
        current_group_dim = num_groups  # 当前是8
        
        # 根据 head_num 设置目标维度
        if head_num <= 8:
            target_group_dim = 1200
        else:
            target_group_dim = 2000
        
        logger.info(f"reshape_v2: head_num={head_num}, current_group_dim={current_group_dim}, "
                f"target_group_dim={target_group_dim}, tensor.shape={tensor.shape}")
        
        repeat_times = target_group_dim // current_group_dim
        padded_length_in_repeat = 0
        chunk_length_per_repeat = chunk_length  # 默认值
        
        if current_group_dim < target_group_dim:
            remainder_groups = target_group_dim % current_group_dim
            
            # 从chunk_length维度切分成repeat_times个
            chunk_length_per_repeat = tensor.shape[1] // repeat_times if repeat_times > 0 else tensor.shape[1]
            remainder_length = tensor.shape[1] % repeat_times if repeat_times > 0 else 0
            
            # 如果无法被repeat_times整除，需要补零
            if remainder_length != 0:
                padding_length = repeat_times - remainder_length
                zero_padding = torch.zeros(tensor.shape[0], padding_length, tensor.shape[2], tensor.shape[3], 
                                        dtype=tensor.dtype)
                tensor = torch.cat([tensor, zero_padding], dim=1)
                del zero_padding
                padded_length_in_repeat = padding_length
                chunk_length_per_repeat = tensor.shape[1] // repeat_times
            
            repeated_parts = []
            for i in range(repeat_times):
                start_idx = i * chunk_length_per_repeat
                end_idx = (i + 1) * chunk_length_per_repeat
                repeated_parts.append(tensor[:, start_idx:end_idx, :, :])
            
            # 处理剩余的组数
            if remainder_groups > 0:
                last_chunk = repeated_parts[-1] if repeated_parts else tensor
                repeated_parts.append(last_chunk[:, :, :remainder_groups, :])
            
            # 在num_groups维度拼接
            if repeated_parts:
                tensor = torch.cat(repeated_parts, dim=2)
                del repeated_parts
        
        if 'tensor_chunks' in locals():
            del tensor_chunks
        
        tensor = tensor.permute(1,2,3,0)
        logger.info(f"DEBUG ENCODER: final tensor.shape = {tensor.shape}")
        
        # 构建reshape参数字典
        reshape_params = {
            'original_length': int(original_length),
            'head_num': int(head_num),
            'head_repeat_times': int(head_repeat_times),
            'height_repeat_times': int(height_repeat_times),
            'chunk_length': int(chunk_length),
            'target_group_dim': int(target_group_dim),
            'repeat_times': int(repeat_times),
            'chunk_length_per_repeat': int(chunk_length_per_repeat),
            'padded_length_in_hr': int(padded_length_in_hr),
            'padded_length_in_repeat': int(padded_length_in_repeat)
        }
        
        return tensor, reshape_params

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

    def _serialize_shadowserve(self, tensor: torch.Tensor):
        """ShadowServe baseline: KVCodec quantization + zlib Deflate, no reshape."""
        logger.info("[BASELINE] ShadowServe encode start")
        t_start = time.perf_counter()

        key_tensors = [tensor[0, layer, :, :] for layer in range(tensor.shape[1])]
        value_tensors = [tensor[1, layer, :, :] for layer in range(tensor.shape[1])]

        combined_max_key, combined_max_value = self.quantize(key_tensors, value_tensors)

        num_layers = len(self.quantized_key)
        tensor_5d_shape = (
            2, num_layers, tensor.shape[2], self.num_heads, self.head_size
        )

        # Prepare per-layer data on CPU before submitting to thread pool
        layer_args = []
        for layer_idx in range(num_layers):
            key_uint8 = (self.quantized_key[layer_idx]).to(torch.uint8)
            value_uint8 = (self.quantized_value[layer_idx]).to(torch.uint8)
            layer_args.append((
                key_uint8, value_uint8,
                tensor_5d_shape, layer_idx,
                combined_max_key[layer_idx], combined_max_value[layer_idx],
            ))

        max_workers = min(num_layers, 8)
        layer_objs = [None] * num_layers
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._serialize_shadowserve_layer, *args): args[3]
                for args in layer_args
            }
            for future in as_completed(futures):
                idx = futures[future]
                layer_objs[idx] = BytesBufferMemoryObj(future.result())

        t_end = time.perf_counter()
        logger.info(f"[BASELINE] ShadowServe encode done: {num_layers} layers, "
                    f"{(t_end - t_start)*1000:.2f} ms")

        del key_tensors, value_tensors, tensor
        return layer_objs

    def _serialize_shadowserve_layer(
        self,
        key_uint8: torch.Tensor,
        value_uint8: torch.Tensor,
        tensor_shape: tuple,
        layer_idx: int,
        max_key: torch.Tensor,
        max_value: torch.Tensor,
    ) -> bytes:
        """Pack one layer's quantized data into ShadowServe binary format.

        Format:
        [magic 4B][shape 5*4B][layer_idx 4B][max_key_size 4B][max_value_size 4B]
        [compressed_size 4B][max_key_bytes][max_value_bytes][compressed_data]
        """
        import struct

        key_bytes = key_uint8.numpy().tobytes()
        value_bytes = value_uint8.numpy().tobytes()
        raw = key_bytes + value_bytes

        compressed = lz4.frame.compress(raw)

        max_key_bytes = max_key.cpu().numpy().tobytes()
        max_value_bytes = max_value.cpu().numpy().tobytes()

        header = struct.pack(
            'I5iiiiI',
            0xAB2A0001,
            tensor_shape[0], tensor_shape[1], tensor_shape[2],
            tensor_shape[3], tensor_shape[4],
            layer_idx,
            len(max_key_bytes),
            len(max_value_bytes),
            len(compressed),
        )
        return header + max_key_bytes + max_value_bytes + compressed

    def _quantize_rtn_int8(self, tensor: torch.Tensor):
        """RTN INT8 quantization: FP16 -> [0, 254] uint8."""
        max_abs = torch.amax(torch.abs(tensor)).item()
        if max_abs == 0:
            return torch.zeros_like(tensor, dtype=torch.uint8), torch.tensor(0.0, dtype=torch.float32)
        delta = max_abs / 127.0
        quantized = torch.round(tensor / delta).clamp(-127, 127).to(torch.int16)
        quantized_uint8 = (quantized + 127).to(torch.uint8)
        return quantized_uint8, torch.tensor(delta, dtype=torch.float32)

    def _compress_h265_gray(self, frames: torch.Tensor, output_path: str):
        """Encode uint8 frames to monochrome H.265 (Y-only, no RGB conversion)."""
        num_frames, height, width = frames.shape
        frames_np = frames.cpu().numpy().astype(np.uint8)
        all_bytes = b''.join([f.tobytes() for f in frames_np])

        process = subprocess.Popen(
            [
                'ffmpeg', '-y',
                '-f', 'rawvideo', '-vcodec', 'rawvideo',
                '-pix_fmt', 'gray',
                '-s', f'{width}x{height}',
                '-r', '32',
                '-i', 'pipe:0',
                '-an',
                '-pix_fmt', 'gray',
                '-c:v', 'libx265',
                '-x265-params', 'qp=1:keyint=1:bframes=0',
                output_path,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_data, stderr_data = process.communicate(input=all_bytes)
        if process.returncode != 0:
            raise RuntimeError(f"FFmpeg H.265 gray encode failed: {stderr_data.decode('utf-8', errors='ignore')}")

        with open(output_path, 'rb') as f:
            return f.read()

    def _serialize_llm265_with_metadata(
        self,
        video_bytes: bytes,
        tensor_shape: tuple,
        num_layers_in_chunk: int,
        layer_start_idx: int,
        delta_key_tensors: list,
        delta_value_tensors: list,
    ) -> bytes:
        """Pack LLM265 chunk into binary format."""
        import struct

        delta_key_bytes = torch.stack(delta_key_tensors).cpu().numpy().tobytes()
        delta_value_bytes = torch.stack(delta_value_tensors).cpu().numpy().tobytes()

        header = struct.pack(
            'I5iiiiiI',
            0xAB3A0001,
            tensor_shape[0], tensor_shape[1], tensor_shape[2],
            tensor_shape[3], tensor_shape[4],
            num_layers_in_chunk,
            layer_start_idx,
            len(delta_key_bytes),
            len(delta_value_bytes),
            len(video_bytes),
        )
        return header + delta_key_bytes + delta_value_bytes + video_bytes

    def _serialize_llm265(self, tensor: torch.Tensor):
        """LLM265 baseline: RTN INT8 quantization + RGB24 H.265 (qp=0)."""
        logger.info("[BASELINE] LLM265 encode start")
        t_start = time.perf_counter()

        num_layers = tensor.shape[1]
        num_tokens = tensor.shape[2]
        hidden_size = tensor.shape[3]
        tensor_5d_shape = (2, num_layers, num_tokens, self.num_heads, self.head_size)

        quantized_frames = []
        max_keys = []
        max_values = []

        BINS = 256
        C = BINS // 2 - 1  # 127

        for layer_idx in range(num_layers):
            key_int8, max_k = self._torch_quant_source(tensor[0, layer_idx, :, :].float(), BINS)
            val_int8, max_v = self._torch_quant_source(tensor[1, layer_idx, :, :].float(), BINS)
            key_uint8 = (key_int8 + C).to(torch.uint8)
            val_uint8 = (val_int8 + C).to(torch.uint8)
            frame = torch.cat([key_uint8, val_uint8], dim=0)
            quantized_frames.append(frame)
            max_keys.append(max_k)
            max_values.append(max_v)

        MAX_DIM = 1024
        frame_height = 2 * num_tokens
        needs_tiling = frame_height > MAX_DIM or hidden_size > MAX_DIM
        if needs_tiling:
            pixels_per_frame = MAX_DIM * MAX_DIM
            total_pixels = frame_height * hidden_size
            frames_per_layer = (total_pixels + pixels_per_frame - 1) // pixels_per_frame
            padded_total = frames_per_layer * pixels_per_frame
            tiled_frames = []
            for f in quantized_frames:
                flat = f.reshape(-1)
                if flat.shape[0] < padded_total:
                    flat = torch.cat([flat, torch.zeros(padded_total - flat.shape[0], dtype=flat.dtype)])
                tiles = flat.reshape(frames_per_layer, MAX_DIM, MAX_DIM)
                tiled_frames.append(tiles)
            quantized_frames = tiled_frames
            logger.info(f"[BASELINE] LLM265 tiling: ({frame_height},{hidden_size}) -> "
                        f"{frames_per_layer} x ({MAX_DIM},{MAX_DIM})")
        else:
            quantized_frames = [f.unsqueeze(0) for f in quantized_frames]
            frames_per_layer = 1

        layers_per_chunk = 3
        num_chunks = (num_layers + layers_per_chunk - 1) // layers_per_chunk
        temp_dir = tempfile.gettempdir()

        def _encode_llm265_chunk(chunk_idx):
            st = chunk_idx * layers_per_chunk
            ed = min(st + layers_per_chunk, num_layers)
            chunk_frames = torch.cat(quantized_frames[st:ed], dim=0)

            output_path = os.path.join(temp_dir, f"llm265_{uuid.uuid4().hex}.mp4")
            try:
                video_bytes = self._compress_h265_rgb(chunk_frames, output_path)
            finally:
                if os.path.exists(output_path):
                    os.remove(output_path)

            return chunk_idx, self._serialize_llm265_with_metadata(
                video_bytes, tensor_5d_shape,
                ed - st, st,
                max_keys[st:ed], max_values[st:ed],
            )

        max_workers = min(num_chunks, 3)
        layer_objs = [None] * num_chunks
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_encode_llm265_chunk, i): i
                for i in range(num_chunks)
            }
            for future in as_completed(futures):
                idx, serialized = future.result()
                layer_objs[idx] = BytesBufferMemoryObj(serialized)

        t_end = time.perf_counter()
        logger.info(f"[BASELINE] LLM265 encode done: {num_chunks} chunks, "
                    f"workers={max_workers}, {(t_end - t_start)*1000:.2f} ms")

        del tensor, quantized_frames
        return layer_objs