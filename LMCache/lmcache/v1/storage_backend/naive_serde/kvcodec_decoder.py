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
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from typing import Optional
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

logger = init_logger(__name__)


class KVCodecDeserializer(Deserializer):
    def __init__(self, config: LMCacheEngineConfig, metadata: LMCacheEngineMetadata):
        self.dtype = metadata.kv_dtype
        self.cachegen_config = KVCodecConfig.from_model_name(metadata.model_name)
        self.chunk_size = config.chunk_size
        self.output_buffer: Optional[torch.Tensor] = None
        self.fmt = metadata.fmt
        self.key_bins = self.make_key_bins(self.cachegen_config)
        self.value_bins = self.make_value_bins(self.cachegen_config)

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

    def get_output_buffer(self, nlayers: int, nchannels: int, ntokens: int):
        if (
            self.output_buffer is None
            or self.output_buffer.shape[1] != 2 * nlayers * nchannels
        ):
            self.output_buffer = torch.zeros(
                (self.chunk_size, 2 * nlayers * nchannels), dtype=torch.uint8
            ).cuda()
        return self.output_buffer[:ntokens, :]

    # TODO(Jiayi): A lot of memory copies can be avoided in this function.
    @_lmcache_nvtx_annotate
    def deserialize(self, buffer_memory_obj: BytesBufferMemoryObj, kwargs) -> MemoryObj:
        gpu_id = kwargs.get("gpu_id", 0)
        # 从 BytesBufferMemoryObj 获取 bytes 数据
        video_bytes = buffer_memory_obj.raw_data
        # 将 bytes 写入临时 MP4 文件
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
            temp_video_path = temp_video.name
            temp_video.write(video_bytes)
        # TODO:获取各种参数
        num_layers, _, num_tokens, num_heads, head_size = buffer_memory_obj.kwargs["tensor_config"]
        self.output_buffer = torch.zeros(
                (num_tokens, 2 * num_layers *  num_heads * head_size), dtype=torch.float16
            ).to(f"cuda:{gpu_id}")
        try:
            # 使用 decode_video_to_tensors 解码视频到 tensor
            # 该函数会直接将解码结果写入 kv_cache
            # TODO(junlong): 现在是一个新的tensor，好像不需要传入vllm的kv tensor，需要修改decode函数
            self.decode_video_to_tensors(
                video_file=temp_video_path,
                kv_cache=self.output_buffer,
                block_id_table=torch.arange(num_layers, device=f"cuda:{gpu_id}"),
                st=0,
                end=num_layers,
                block_size=self.chunk_size,
                seq_len=num_tokens,
                gpu_id=gpu_id
            )
            
            memory_obj = TensorMemoryObj(
                raw_data=self.output_buffer,
                metadata=MemoryObjMetadata(
                    shape=self.output_buffer.shape,
                    dtype=self.output_buffer.dtype,
                    address=-1,
                    phy_size=self.output_buffer.numel() * self.output_buffer.element_size(),
                    ref_count=-1,  # HACK: avoid mis-free
                    fmt=MemoryFormat.KV_2LTD,
                ),
                parent_allocator=None,
            )
            
            return memory_obj
            
        finally:
            # 清理临时文件
            if os.path.exists(temp_video_path):
                os.unlink(temp_video_path)

    # 异步设置管道状态为 NULL
    def set_pipeline_null(self, pipeline):
        pipeline.set_state(Gst.State.NULL)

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
        token_len = self.GetInputTokenLengthFromVideoFile(video_file)
        headnum,headdim = kv_cache[0][0, 0, 0, :, :].shape[-2],kv_cache[0][0, 0, 0, :, :].shape[-1]
        frame_counter = {"count": 0}

        def on_frame_probed(pad, info):
            buf = info.get_buffer()
            caps = pad.get_current_caps()
            tensor = buffer_to_image_tensor(buf, caps)

            tensor,idxs_tensor = self.reverse_one_frame(tensor,frame_counter["count"],token_len,headnum*2,headdim)#这里headnum*2是因为k的headnum和v的headnum
            tensor  = tensor.reshape(tensor.shape[0],tensor.shape[1],headnum*2,headdim) #前16层为k 后16层为v
            nonlocal end 
            end = min(end,headnum)#避免超越层数
            for i in range(st, end):#层号例如012 345 678 

                # 直接使用GPU tensor，避免CPU到GPU传输
                js = torch.clamp(idxs_tensor, max=seq_len-1)  # 确保索引不超过seq_len-1
                                # 获取kv_cache的数据类型并转换tensor
                
                # 缓存block_id_table到GPU，避免重复转换
                if not hasattr(on_frame_probed, 'block_id_table_gpu'):
                    on_frame_probed.block_id_table_gpu = torch.tensor(block_id_table, device=tensor.device, dtype=torch.long)
                
                # 计算块索引，并确保不越界
                block_indices = js // block_size
                # 限制块索引在有效范围内  
                max_block_idx = len(block_id_table) - 1
                block_indices = torch.clamp(block_indices, min=0, max=max_block_idx)
                block_numbers = on_frame_probed.block_id_table_gpu[block_indices]
                block_offsets = js % block_size

                kv_dtype = kv_cache[i].dtype
                tensor = tensor.to(dtype=kv_dtype)

                # 批量写入 K 和 V
                # k 部分
                kv_cache[i][0, block_numbers, block_offsets, :, :] = tensor[i % 3, :, :headnum, :]
                # v 部分
                kv_cache[i][1, block_numbers, block_offsets, :, :] = tensor[i % 3, :, headnum:, :]

            if tensor is not None:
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