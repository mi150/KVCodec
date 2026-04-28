# LLM265 NVDEC 解码设计

Date: 2026-04-28

## 概述

将 LLM265 baseline 的解码路径从 CPU ffmpeg 改为 NVDEC 硬件解码，与 KVCodec 保持一致的解码硬件路径。核心思路：不使用 `decode_video_to_paged_memory_cpp`（该函数耦合了 KVCodec 的 reshape 逻辑），而是新增一个简单的 C++ NVDEC 解码函数，只返回原始帧 tensor，反量化和 paged memory 写入在 Python 侧完成。

## 设计决策

| 决策点 | 选择 | 原因 |
|--------|------|------|
| 像素格式 | 编码器改为 rgb24（R=data, GB=0） | GStreamer NVDEC pipeline 输出 RGB，解码后取 R 通道即可 |
| C++ 解码函数 | 新增 `decode_video_to_tensor_simple_cpp` | 现有函数都耦合了 KVCodec reshape，LLM265 不需要 reshape |
| 多进程 | 复用 DecodeDispatcher | 与 KVCodec 保持一致的多进程架构 |
| 解码-反量化分离 | Worker 内两阶段执行 | C++ 只做 NVDEC 解码，Python 做反量化 + paged write |

## 架构

```
编码路径（不变，仅改像素格式）:
  tensor → RTN INT8 量化 → uint8 灰度帧
  → 扩展为 RGB（R=data, GB=0）
  → ffmpeg libx265 rgb24 qp=0 → mp4 容器
  → 二进制打包（header + delta + video_bytes）

解码路径（改动）:
  serialized_data
  → _deserialize_llm265_metadata()  [Python, cache_engine]
     提取 video_bytes, delta_keys, delta_values, shape 信息
  → decode_dispatcher.submit_task(mode="llm265", ...)  [cache_engine]
  → Worker 进程:
     1. 写临时 mp4 文件
     2. 预分配 output_buffer [num_frames, H, W, 3] uint8 GPU
     3. c_ops.decode_video_to_tensor_simple_cpp(path, buffer, gpu_id)
        → GStreamer + nvv4l2decoder + nvvideoconvert → RGB NVMM
        → 逐帧 cudaMemcpy 到 output_buffer
     4. 取 R 通道: frames_gray = output_buffer[:,:,:,0]
     5. 逐层反量化:
        key_fp = (key_uint8.float() - 127) * delta_k → float16
        val_fp = (val_uint8.float() - 127) * delta_v → float16
     6. reshape [num_tokens, num_heads, head_size] → paged memory write
  → cache_engine 设置 layer_ready 信号
```

---

## 涉及文件

| 文件 | 操作 | 职责 |
|------|------|------|
| `LMCache/csrc/gst_decode.cpp` | 修改 | 新增 `decode_video_to_tensor_simple_cpp` 和 `on_frame_probed_simple` |
| `LMCache/csrc/pybind.cpp` | 修改 | 导出新函数 |
| `LMCache/lmcache/v1/storage_backend/naive_serde/kvcodec_encoder.py` | 修改 | `_compress_h265_gray` → `_compress_h265_rgb`，gray→rgb24 |
| `LMCache/lmcache/v1/multiprocess_decode/worker.py` | 修改 | 新增 LLM265 解码分支 |
| `LMCache/lmcache/v1/cache_engine.py` | 修改 | LLM265 retrieve 路径改为通过 dispatcher 提交 |
| `LMCache/lmcache/v1/storage_backend/naive_serde/kvcodec_decoder.py` | 修改 | 保留 `_deserialize_llm265_metadata`，移除 `_decode_h265_gray_to_tensor` |

---

## 详细设计

### 1. 编码器改动：gray → rgb24

修改 `kvcodec_encoder.py` 中的 `_compress_h265_gray()` 方法。

**改动前**：
- 输入：`[num_frames, height, width]` uint8
- ffmpeg：`-pix_fmt gray -c:v libx265`

**改动后**（重命名为 `_compress_h265_rgb`）：
- 输入：`[num_frames, height, width]` uint8
- 扩展为 `[num_frames, height, width, 3]`：R=data, G=B=0
- ffmpeg：`-pix_fmt rgb24 -c:v libx265 -x265-params qp=0:no-sao=1:no-deblock=1`
- 输出容器：mp4（GStreamer qtdemux 兼容）

```python
def _compress_h265_rgb(self, frames: torch.Tensor, output_path: str):
    num_frames, height, width = frames.shape
    # 扩展为 RGB: R=data, G=B=0
    rgb_frames = torch.zeros(num_frames, height, width, 3, dtype=torch.uint8)
    rgb_frames[:, :, :, 0] = frames  # R channel = grayscale data
    frames_np = rgb_frames.cpu().numpy()
    all_bytes = b''.join([f.tobytes() for f in frames_np])

    process = subprocess.Popen(
        [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}',
            '-r', '32',
            '-i', 'pipe:0',
            '-an',
            '-c:v', 'libx265',
            '-x265-params', 'qp=0:no-sao=1:no-deblock=1:wpp=1',
            output_path,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout_data, stderr_data = process.communicate(input=all_bytes)
    if process.returncode != 0:
        raise RuntimeError(f"FFmpeg H.265 RGB encode failed: {stderr_data.decode('utf-8', errors='ignore')}")

    with open(output_path, 'rb') as f:
        return f.read()
```

`_serialize_llm265()` 中调用处从 `_compress_h265_gray` 改为 `_compress_h265_rgb`，其余不变。

### 2. C++ 新增 `decode_video_to_tensor_simple_cpp`

在 `gst_decode.cpp` 中新增。

#### 2.1 简单解码上下文

```cpp
struct DecodeContextSimple {
    at::Tensor output_buffer;  // [num_frames, H, W, 3] uint8 CUDA
    int gpu_id;
    int frame_count;
    cudaStream_t decode_stream;
};
```

#### 2.2 简单帧回调

```cpp
static GstPadProbeReturn on_frame_probed_simple(
    GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
    if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER))
        return GST_PAD_PROBE_OK;

    auto* ctx = reinterpret_cast<DecodeContextSimple*>(user_data);
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buf) return GST_PAD_PROBE_OK;

    at::cuda::CUDAStreamGuard stream_guard(
        at::cuda::getStreamFromExternal(ctx->decode_stream, ctx->gpu_id));

    // 复用现有 buffer_to_image_tensor: 返回 [H, W, 3] uint8 GPU tensor
    at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id);

    // 直接拷贝到 output_buffer 的对应帧位置
    ctx->output_buffer[ctx->frame_count].copy_(frame);
    ctx->frame_count += 1;

    return GST_PAD_PROBE_OK;
}
```

#### 2.3 主函数

```cpp
void decode_video_to_tensor_simple_cpp(
    const std::string& video_file,
    at::Tensor output_buffer,
    int gpu_id) {

    TORCH_CHECK(output_buffer.is_cuda(), "output_buffer must be CUDA tensor");
    TORCH_CHECK(output_buffer.dim() == 4, "output_buffer must be 4D [N,H,W,3]");

    ensure_gst_init();

    cudaStream_t decode_stream;
    cudaStreamCreateWithFlags(&decode_stream, cudaStreamNonBlocking);

    DecodeContextSimple ctx{
        .output_buffer = output_buffer,
        .gpu_id = gpu_id,
        .frame_count = 0,
        .decode_stream = decode_stream
    };

    // 复用现有 GStreamer pipeline（与 KVCodec 完全一致）
    std::string pipeline_desc =
        std::string("filesrc location=") + video_file + " ! "
        "qtdemux ! queue ! "
        "h265parse ! queue ! "
        "nvv4l2decoder gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
        "nvvideoconvert gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
        "video/x-raw(memory:NVMM) ! queue ! "
        "fakesink name=fakesink sync=0 async=0";

    // ... 标准 GStreamer pipeline 启动/运行/清理（与现有代码一致）
    // 使用 on_frame_probed_simple 作为 probe 回调
}
```

#### 2.4 pybind 导出

```cpp
m.def("decode_video_to_tensor_simple_cpp", &decode_video_to_tensor_simple_cpp,
      py::arg("video_file"), py::arg("output_buffer"), py::arg("gpu_id"),
      py::call_guard<py::gil_scoped_release>());
```

### 3. Worker 集成

修改 `LMCache/lmcache/v1/multiprocess_decode/worker.py`。

#### 3.1 任务类型扩展

在 worker 的任务处理循环中，根据 `decode_mode` 字段分发：

```python
if task.decode_mode == "llm265":
    self._process_llm265_task(task)
else:
    self._process_kvcodec_task(task)  # 现有逻辑
```

#### 3.2 LLM265 Worker 处理流程

```python
def _process_llm265_task(self, task):
    temp_path = None
    try:
        # 1. 写临时 mp4
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            temp_path = f.name
            f.write(task.video_bytes)

        # 2. 预分配 output buffer
        num_frames = task.num_layers_in_chunk
        height = 2 * task.num_tokens
        width = task.num_heads * task.head_size  # hidden_size
        output_buffer = torch.zeros(
            [num_frames, height, width, 3],
            dtype=torch.uint8, device=f'cuda:{self.gpu_id}')

        # 3. NVDEC 解码
        c_ops.decode_video_to_tensor_simple_cpp(temp_path, output_buffer, self.gpu_id)

        # 4. 取 R 通道
        frames_gray = output_buffer[:, :, :, 0]  # [num_frames, 2*num_tokens, hidden_size]

        # 5. 逐层反量化 + paged write
        for i in range(num_frames):
            layer_id = task.layer_start_idx + i
            if layer_id >= task.total_num_layers:
                break

            key_uint8 = frames_gray[i, :task.num_tokens, :]
            val_uint8 = frames_gray[i, task.num_tokens:, :]

            dk = task.delta_keys[i].item()
            dv = task.delta_values[i].item()

            key_fp = ((key_uint8.float() - 127.0) * dk).to(torch.float16)
            val_fp = ((val_uint8.float() - 127.0) * dv).to(torch.float16)

            key_fp = key_fp.reshape(task.num_tokens, task.num_heads, task.head_size)
            val_fp = val_fp.reshape(task.num_tokens, task.num_heads, task.head_size)

            # paged memory write
            layer_data = torch.stack([key_fp, val_fp], dim=0)  # [2, num_tokens, num_heads, head_size]
            kv_cache = task.kv_caches[layer_id]
            valid_slots = task.slot_mapping[:task.num_tokens]
            valid_mask = valid_slots >= 0
            valid_slots_filtered = valid_slots[valid_mask]
            if valid_slots_filtered.numel() > 0:
                page_size = kv_cache.shape[2]
                page_indices = valid_slots_filtered // page_size
                page_offsets = valid_slots_filtered % page_size
                kv_cache[:, page_indices, page_offsets, :, :] = \
                    layer_data[:, valid_mask, :, :].to(kv_cache.dtype)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        del output_buffer
```

### 4. cache_engine.py LLM265 retrieve 路径

修改 `_layerwise_load_worker` 中的 `BASELINE_LLM265` 分支。

**改动前**：直接在主进程用 ffmpeg CPU 解码
**改动后**：

```python
if os.environ.get("BASELINE_LLM265", "0") == "1":
    t_fetch_start = time.perf_counter()
    memory_objs = []
    futures = []

    for location, blocks in block_mapping.items():
        backend = self.storage_manager.storage_backends.get(location)
        for key, start, end in blocks:
            for video_idx in range(num_videos):
                memory_obj = backend.batched_get_serialized_layer(key, video_idx)
                if memory_obj is None:
                    continue

                serialized_data = memory_obj.raw_data
                (vid_bytes, tensor_shape, nlc, layer_start,
                 delta_keys, delta_values) = \
                    deserializer._deserialize_llm265_metadata(serialized_data)

                _, _nl, num_tokens, num_heads, head_size = tensor_shape

                # 通过 dispatcher 提交 LLM265 解码任务
                future = decode_dispatcher.submit_task(
                    decode_mode="llm265",
                    video_bytes=vid_bytes,
                    num_layers_in_chunk=nlc,
                    layer_start_idx=layer_start,
                    num_tokens=num_tokens,
                    num_heads=num_heads,
                    head_size=head_size,
                    delta_keys=delta_keys,
                    delta_values=delta_values,
                    total_num_layers=self.num_layers,
                    kv_caches=kv_caches,
                    slot_mapping=slot_mapping_cuda,
                )
                futures.append((future, layer_start, nlc))
                memory_objs.append(memory_obj)

    # 等待所有 worker 完成，逐层设置 layer_ready
    for future, layer_start, nlc in futures:
        future.result()
        for i in range(nlc):
            layer_id = layer_start + i
            if deserialize_signal is not None and req_id is not None:
                deserialize_signal.set_layer_ready(req_id, layer_id)

    # 后续清理逻辑与现有路径一致
    ...
    return
```

### 5. 错误处理

| 场景 | 处理 |
|------|------|
| NVDEC 解码帧数 ≠ header 中 num_layers_in_chunk | Worker log error，跳过该 chunk |
| 临时 mp4 文件 | finally 块中 os.unlink |
| GStreamer/NVDEC 初始化失败 | 直接抛异常，不 fallback 到 CPU |
| mp4 容器格式不兼容 | 编码器确保输出 mp4（qtdemux 兼容） |

### 6. 与现有设计 spec 的关系

本设计修改了 `docs/superpowers/specs/2026-04-28-baseline-encoders-design.md` 中 LLM265 的 Decoder 路径部分：
- 原设计：ffmpeg CPU 解码灰度视频
- 新设计：NVDEC 硬件解码 RGB 视频（R=data），通过 DecodeDispatcher 多进程执行
- 编码器从 gray 改为 rgb24
- ShadowServe baseline 不受影响
