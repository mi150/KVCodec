# SPDX-License-Identifier: Apache-2.0
# Third Party
import torch
import numpy as np
import os
import subprocess
import tempfile
import uuid
import time
import fcntl
import threading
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

_kvcodec_dump_video_thread_lock = threading.Lock()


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
        self.worker_id = metadata.worker_id
        self.kv_shape = metadata.kv_shape
        # 从 kv_shape 中提取 num_heads 和 head_size
        # kv_shape = (num_layer, 2, chunk_size, num_kv_head, head_size)
        self.num_heads = metadata.kv_shape[3]
        self.head_size = metadata.kv_shape[4]
        self.cpu_count = os.cpu_count() or 1
        # CPU 多核并行参数，可通过环境变量覆盖：
        # - KV_CODEC_QUANT_WORKERS: 量化阶段并行 layer 数
        # - KV_CODEC_ENCODE_WORKERS: 同时启动的 ffmpeg 编码进程数
        # - KV_CODEC_FFMPEG_THREADS: 每个 ffmpeg/libx265 进程使用的线程数
        # 默认值会偏保守，避免在 192 核等大机器上因嵌套并行导致编码和 TTFT 变慢。
        self.quant_workers = self._read_positive_int_env("KV_CODEC_QUANT_WORKERS")
        self.encode_workers = self._read_positive_int_env("KV_CODEC_ENCODE_WORKERS")
        self.ffmpeg_threads = self._read_positive_int_env("KV_CODEC_FFMPEG_THREADS")
        logger.info(f"KVCodecSerializer: num_heads={self.num_heads}, head_size={self.head_size}")

    @staticmethod
    def _read_positive_int_env(name: str):
        value = os.environ.get(name)
        if value is None:
            return None
        try:
            value = int(value)
        except ValueError:
            logger.warning(f"Ignore invalid {name}={value!r}, expected positive int")
            return None
        if value <= 0:
            logger.warning(f"Ignore invalid {name}={value}, expected positive int")
            return None
        return value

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
        return self._serialize_tensor(tensor, layer_start_idx=0, split_videos=True)

    def serialize_layer_group(
        self,
        memory_objs: list[MemoryObj],
        layer_start_idx: int,
    ) -> BytesBufferMemoryObj:
        """
        Serialize 1-3 layer-wise KV_T2D MemoryObjs into one kvcodec video group.
        """
        if not memory_objs:
            raise ValueError("memory_objs must not be empty")
        tensors = []
        for memory_obj in memory_objs:
            assert memory_obj.tensor is not None
            layer_tensor = memory_obj.tensor.cpu()
            if layer_tensor.ndim != 3:
                raise ValueError(
                    "KVCodec layer group expects a 3-D single-layer tensor, "
                    f"got shape {tuple(layer_tensor.shape)}"
                )
            if layer_tensor.shape[0] == 2:
                tensors.append(layer_tensor)
            elif layer_tensor.shape[1] == 2:
                tensors.append(layer_tensor.permute(1, 0, 2).contiguous())
            else:
                raise ValueError(
                    "KVCodec layer group expects KV layout [2, tokens, hidden] "
                    f"or [tokens, 2, hidden], got shape {tuple(layer_tensor.shape)}"
                )
        tensor = torch.stack(tensors, dim=1)
        serialized_objs = self._serialize_tensor(
            tensor,
            layer_start_idx=layer_start_idx,
            split_videos=False,
        )
        assert len(serialized_objs) == 1, (
            "layer group serialization should produce exactly one video object"
        )
        return serialized_objs[0]

    def _serialize_tensor(
        self,
        tensor: torch.Tensor,
        layer_start_idx: int = 0,
        split_videos: bool = True,
    ) -> list[BytesBufferMemoryObj]:
        # tensor is [2, num_layers, num_tokens, hidden_size]
        
        # 在编码之前先进行量化
        logger.info(
            f"Starting quantization: tensor.shape = {tensor.shape}, "
            f"layer_start_idx={layer_start_idx}"
        )
        
        # 分离 key 和 value tensors
        # tensor[0] 是 key tensors: [num_layers, num_tokens, hidden_size]
        # tensor[1] 是 value tensors: [num_layers, num_tokens, hidden_size]
        key_tensors = [tensor[0, layer, :, :] for layer in range(tensor.shape[1])]
        value_tensors = [tensor[1, layer, :, :] for layer in range(tensor.shape[1])]
        
        # 执行量化
        tq1 = time.perf_counter()
        (
            combined_max_key,
            combined_max_value,
            quantized_key_list,
            quantized_value_list,
        ) = self.quantize(
            key_tensors,
            value_tensors,
            layer_start_idx=layer_start_idx,
        )
        tq2 = time.perf_counter()
        logger.info(f"Quantize takes {(tq2 - tq1) * 1000:.6f} msec")
        
        # 重新组合量化后的 int8 tensors（而不是 max tensors）
        num_layers = len(quantized_key_list)
        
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
        
        # 分组序列化：每个视频包含最多3层，需要携带对应层数的max tensors。
        num_chunks = len(videos_bytes)
        layer_objs = []
        
        for video_idx in range(num_chunks):
            group_start = video_idx * 3
            group_end = min(group_start + 3, num_layers)
            layer_max_key = combined_max_key[group_start:group_end]
            layer_max_value = combined_max_value[group_start:group_end]
            
            # 序列化单个layer的数据
            serialized_bytes = self._serialize_videos_with_metadata(
                    [videos_bytes[video_idx]],  # 单个video group
                tensor.shape, 
                    layer_max_key, 
                    layer_max_value,
                reshape_params
            )
                
            layer_obj = BytesBufferMemoryObj(serialized_bytes)
            layer_objs.append(layer_obj)
        
        logger.info(f"DEBUG ENCODER: Created {len(layer_objs)} video BytesBufferMemoryObjs")
        
        # Liang: 清空中间 tensor，释放内存
        del tensor, key_tensors, value_tensors, quantized_tensor, quantized_tensor_uint8
        del combined_max_key, combined_max_value
        del quantized_key_list, quantized_value_list
        del stacked_key, stacked_value
        # torch.cuda.empty_cache()  # Jinghan: 不需要清空 CUDA 缓存
        
        if not split_videos and len(layer_objs) != 1:
            raise ValueError(
                f"Expected one serialized video for layer group, got {len(layer_objs)}"
            )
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

    def compress_tensor_to_h265_lossless(
        self, tensor, output_video_path, layer, fps=32, qp=0, ffmpeg_threads=None
    ):
        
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
                '-preset', 'ultrafast',        # 极速预设：放弃所有为了减小体积而做的试探性搜索
                # '-tune', 'zerolatency',        # 零延迟：强制关闭B帧并关闭前向参考缓冲，对流水线吞吐量极大提升
                '-x265-params', 
                (
                    'lossless=1:'      # 保持无损
                    # 'bframes=0:'       # 禁用B帧 (极大降低延迟)
                    # 'ref=1:'           # 仅参考1帧 (降低显存带宽)
                    'no-sao=1:'        # 关闭SAO滤波 (减少计算)
                    'no-deblock=1:'    # 关闭去块滤波 (减少计算)
                    'wpp=1:'           # 确保并行处理开启
                    # 'frame-threads=16:'         # 并行编码多个完整的帧（取值为0～16，默认自动，手动设大会吃大量内存但速度暴增）
                    # 'pme=1:'                   # 开启预测运动估计并行计算 (PME)
                    # 'pmode=1:'                 # 开启并行模式决策 (PMode)
                    f'pools={ffmpeg_threads or 0}:' # 明确分配计算池大小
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

    def _maybe_dump_debug_video(
        self,
        video_bytes: bytes,
        reshape_params: dict,
        head_num: int,
        num_layers_in_video: int,
        chunk_idx: int,
    ) -> None:
        """Optionally persist encoded KVCodec video bytes for offline decode profiling."""
        dump_dir = os.environ.get("KV_CODEC_DUMP_VIDEO_DIR")
        if not dump_dir:
            return

        dump_worker_id = os.environ.get("KV_CODEC_DUMP_VIDEO_WORKER_ID")
        if dump_worker_id is not None:
            try:
                if int(dump_worker_id) != int(self.worker_id):
                    return
            except ValueError:
                logger.warning(
                    "Ignore invalid KV_CODEC_DUMP_VIDEO_WORKER_ID=%r, expected integer",
                    dump_worker_id,
                )
                return

        raw_limit = os.environ.get("KV_CODEC_DUMP_VIDEO_LIMIT", "1")
        try:
            dump_limit = int(raw_limit)
        except ValueError:
            logger.warning(
                "Ignore invalid KV_CODEC_DUMP_VIDEO_LIMIT=%r, expected integer",
                raw_limit,
            )
            return
        if dump_limit <= 0:
            return

        try:
            os.makedirs(dump_dir, exist_ok=True)
            lock_path = os.path.join(dump_dir, ".kvcodec_dump_video.lock")
            count_path = os.path.join(dump_dir, ".kvcodec_dump_video_count")

            with _kvcodec_dump_video_thread_lock:
                with open(lock_path, "a+", encoding="utf-8") as lock_file:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        dumped_count = 0
                        if os.path.exists(count_path):
                            try:
                                with open(count_path, "r", encoding="utf-8") as f:
                                    dumped_count = int((f.read() or "0").strip())
                            except ValueError:
                                logger.warning(
                                    "Reset invalid KVCodec dump count file: %s",
                                    count_path,
                                )
                                dumped_count = 0

                        if dumped_count >= dump_limit:
                            return

                        dump_index = dumped_count + 1
                        seq_len = int(
                            reshape_params.get("original_length", self.chunk_size)
                        )
                        model_slug = self.model_name.split("/")[-1]
                        is_llama33_70b = "llama-3.3" in self.model_name.lower()

                        if is_llama33_70b and seq_len == 20000 and int(head_num) == 2:
                            if dump_index == 1 and int(num_layers_in_video) == 3:
                                filename = (
                                    "kvcodec_llama33_70b_seq20000_"
                                    "head2_layers3_first.mp4"
                                )
                            else:
                                filename = (
                                    "kvcodec_llama33_70b_seq20000_"
                                    f"head2_layers{num_layers_in_video}_"
                                    f"worker{self.worker_id}_dump{dump_index:04d}.mp4"
                                )
                        else:
                            filename = (
                                f"kvcodec_{model_slug}_seq{seq_len}_head{head_num}_"
                                f"layers{num_layers_in_video}_worker{self.worker_id}_"
                                f"chunk{chunk_idx}_dump{dump_index:04d}.mp4"
                            )
                        output_path = os.path.join(dump_dir, filename)
                        tmp_path = f"{output_path}.tmp.{os.getpid()}"

                        with open(tmp_path, "wb") as f:
                            f.write(video_bytes)
                        os.replace(tmp_path, output_path)

                        count_tmp_path = f"{count_path}.tmp.{os.getpid()}"
                        with open(count_tmp_path, "w", encoding="utf-8") as f:
                            f.write(str(dump_index))
                        os.replace(count_tmp_path, count_path)

                        logger.info(
                            "Dumped KVCodec encoded video for profiling: %s "
                            "(%d bytes, %d/%d)",
                            output_path,
                            len(video_bytes),
                            dump_index,
                            dump_limit,
                        )
                    finally:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception as e:
            logger.warning("Failed to dump KVCodec debug video: %s", e)

    def _encode_single_chunk(
        self, encode_h264_k_chunk, encode_h264_v_chunk, head_num, layer_idx,
        temp_dir, chunk_idx, resolution=None, ffmpeg_threads=None
    ):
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
            video_bytes = self.compress_tensor_to_h265_lossless(
                test_kv, output_video_path, layer_idx, ffmpeg_threads=ffmpeg_threads
            )
            self._maybe_dump_debug_video(
                video_bytes,
                reshape_params_k,
                head_num,
                int(encode_h264_k_chunk.shape[1]),
                chunk_idx,
            )
            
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
        
        # CPU 多核并行策略：同时跑多个 ffmpeg 进程，每个进程再使用若干 x265 线程。
        # 注意不要按 cpu_count 直接启动过多 ffmpeg：x265 本身已多线程，且编码吃内存带宽。
        if max_workers is None:
            default_encode_workers = min(num_chunks, max(1, self.cpu_count // 32), 8)
            max_workers = self.encode_workers or default_encode_workers
        max_workers = max(1, min(max_workers, num_chunks))

        ffmpeg_threads = self.ffmpeg_threads
        if ffmpeg_threads is None:
            # 给系统、推理服务控制线程和 PyTorch op 留 CPU 余量，默认不打满 192 核。
            ffmpeg_threads = min(16, max(1, self.cpu_count // (max_workers * 2)))
        ffmpeg_threads = max(1, ffmpeg_threads)

        logger.info(
            f"使用CPU多核并发编码: chunks={num_chunks}, "
            f"ffmpeg进程数={max_workers}, 每进程线程数={ffmpeg_threads}, "
            f"cpu_count={self.cpu_count}"
        )
        
        reshape_params = None  # 保存reshape参数（所有chunk应该一致）
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_chunk = {
                executor.submit(
                    self._encode_single_chunk,
                    k_chunk, v_chunk, head_num, layer_idx, temp_dir, chunk_idx,
                    ffmpeg_threads=ffmpeg_threads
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

    def quantize(self, key_tensor, value_tensor, layer_start_idx: int = 0):
        """
        Quantize the key and value tensors using QuantizationSpec configuration
        
        Args:
            key_tensor: List or tensor of key tensors for each layer
            value_tensor: List or tensor of value tensors for each layer
        
        Returns:
            Tuple of (combined_max_key, combined_max_value,
            quantized_key, quantized_value)
        """
        num_layers = len(key_tensor)
        quantized_key = [None] * num_layers
        max_tensors_key = [None] * num_layers
        quantized_value = [None] * num_layers
        max_tensors_value = [None] * num_layers

        # PyTorch 的 CPU tensor op 自身通常也会使用 intra-op 线程。
        # 如果这里按 cpu_count 开很多 Python worker，会形成嵌套并行：
        # workers * torch intra-op threads，容易把 CPU 和内存带宽打爆，反而变慢。
        default_quant_workers = min(num_layers, max(1, self.cpu_count // 24), 8)
        workers = self.quant_workers or default_quant_workers
        workers = max(1, min(workers, num_layers))
        logger.info(
            f"使用CPU多核并行量化: layers={num_layers}, workers={workers}, "
            f"cpu_count={self.cpu_count}"
        )

        def quantize_one(layer):
            global_layer = layer_start_idx + layer
            key_bins = int(self.key_bins[global_layer].item())
            value_bins = int(self.value_bins[global_layer].item())
            q_key, max_key = self._torch_quant_source(key_tensor[layer].float(), key_bins)
            q_value, max_value = self._torch_quant_source(
                value_tensor[layer].float(), value_bins
            )
            q_key = q_key + key_bins // 2 - 1
            q_value = q_value + value_bins // 2 - 1
            return layer, q_key, max_key, q_value, max_value

        if workers == 1:
            results = map(quantize_one, range(num_layers))
            for layer, q_key, max_key, q_value, max_value in results:
                quantized_key[layer] = q_key
                max_tensors_key[layer] = max_key
                quantized_value[layer] = q_value
                max_tensors_value[layer] = max_value
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(quantize_one, layer) for layer in range(num_layers)]
                completed = 0
                for future in as_completed(futures):
                    layer, q_key, max_key, q_value, max_value = future.result()
                    quantized_key[layer] = q_key
                    max_tensors_key[layer] = max_key
                    quantized_value[layer] = q_value
                    max_tensors_value[layer] = max_value
                    completed += 1
                    if completed % max(1, num_layers // 10) == 0:
                        logger.info(f"量化进度: {completed}/{num_layers} layers完成")

        combined_tensor_key = torch.stack(max_tensors_key)
        combined_tensor_value = torch.stack(max_tensors_value)
        
        # 保存量化结果以供后续使用；保持原有 dict 接口，避免影响 serialize 中的读取逻辑。
        self.quantized_key = {layer: quantized_key[layer] for layer in range(num_layers)}
        self.max_tensors_key = {layer: max_tensors_key[layer] for layer in range(num_layers)}
        self.quantized_value = {layer: quantized_value[layer] for layer in range(num_layers)}
        self.max_tensors_value = {
            layer: max_tensors_value[layer] for layer in range(num_layers)
        }
        
        return (
            combined_tensor_key,
            combined_tensor_value,
            quantized_key,
            quantized_value,
        )
    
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
