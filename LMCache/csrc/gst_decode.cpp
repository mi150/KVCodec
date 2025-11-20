// SPDX-License-Identifier: Apache-2.0

#include <gst/gst.h>
#include <gst/video/video.h>

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>

#include <stdexcept>
#include <string>
#include <mutex>
#include <atomic>

// DeepStream NvBufSurface
#include <nvbufsurface.h>
// 颜色空间/格式转换
#include <nvbufsurftransform.h>

// LMCache kernel声明
#include "mem_kernels.cuh"

namespace {

// 全局GStreamer初始化标志和互斥锁
static std::mutex gst_init_mutex;
static std::atomic<bool> gst_initialized{false};

// NvBufSurface操作互斥锁（NvBufSurfaceCopy不是线程安全的）
static std::mutex nvbuf_mutex;

// 确保GStreamer只初始化一次（线程安全）
static void ensure_gst_init() {
  if (!gst_initialized.load()) {
    std::lock_guard<std::mutex> lock(gst_init_mutex);
    if (!gst_initialized.load()) {
      gst_init(nullptr, nullptr);
      gst_initialized.store(true);
    }
  }
}

struct DecodeContext {
  at::Tensor output_buffer; // 仅支持 5D: [num_layers, 2, seq_len, headnum, headdim]
  int st;
  int end;
  int seq_len;
  int gpu_id;
  int headnum;
  int headdim;
  int frame_count;

  std::pair<at::Tensor, at::Tensor> reverse_one_frame(const at::Tensor& frame) {
    // 复现 Python 版 reverse_one_frame 的张量变换（基于 ATen）
    at::Tensor f = frame;
    if (f.dim() == 3) {
      f = f.unsqueeze(0); // [1, H, W, 3]
    }

    const int64_t Ff = f.size(0); // number of frames (通常1)
    const int64_t Ht = f.size(1); // 高度
    const int64_t Feat_concat = f.size(2); // 宽度 (这里把宽当成拼接的特征维)
    const int64_t B = f.size(3); // 通道数（通常为 3）

    const int64_t head_num = static_cast<int64_t>(headnum) * 2; // K 与 V 已在通道维拼接
    const int64_t feature_block = static_cast<int64_t>(headdim);

    const int64_t x = Ht / head_num;
    const int64_t y = Feat_concat / feature_block;
    const int64_t num_chunks = y;
    const int64_t length = x * y;
    const int64_t F = static_cast<int64_t>(seq_len) / length;
    const int64_t repeat_times = Ht / head_num;
    const int64_t chunk_length = F * repeat_times;

    // 维度置换与变形与 Python 版本一致
    at::Tensor t = f.permute({3, 0, 1, 2});                                   // [B, Ff, Ht, Feat]
    t = t.reshape({B, Ff, repeat_times, head_num, num_chunks, feature_block});
    t = t.reshape({B, repeat_times, head_num, num_chunks, feature_block});
    t = t.permute({0, 3, 1, 2, 4});                                           // [B, num_chunks, repeat_times, head_num, feat]
    t = t.reshape({B, num_chunks * repeat_times, head_num, feature_block});   // [B, length, head_num, feat]
    t = t.reshape({B, length, head_num * feature_block});                     // [B, length, head_num*feat]

    // 在当前设备上构造索引张量
    auto device = f.device();
    at::Tensor k_values = at::arange(num_chunks, at::TensorOptions().dtype(at::kLong).device(device));
    at::Tensor g_values = at::arange(repeat_times, at::TensorOptions().dtype(at::kLong).device(device));
    at::Tensor base_values = k_values.unsqueeze(1) * chunk_length;            // 形状 [num_chunks, 1]
    at::Tensor idxs_tensor = base_values + g_values.unsqueeze(0) * F + frame_count; // 形状 [num_chunks, repeat_times]
    idxs_tensor = idxs_tensor.flatten();                                      // 展平成一维（长度为 length）

    // 返回形状为 [batch, length, 2*headnum, headdim]
    t = t.reshape({B, length, static_cast<int64_t>(headnum) * 2, headdim});
    return {t, idxs_tensor};
  }
};

// 新增：支持直接传输到paged memory的解码上下文
struct DecodeContextDirect {
  int st;                       // 起始层
  int end;                      // 结束层
  int seq_len;                  // 序列长度
  int gpu_id;                   // GPU设备ID
  int headnum;                  // 注意力头数
  int headdim;                  // 每个头的维度
  int frame_count;              // 当前处理的帧数
  int page_buffer_size;         // page buffer大小
  
  at::Tensor kv_cache_pointers; // [num_layers] 每层的page buffer指针
  at::Tensor slot_mapping;      // [seq_len] 完整的slot映射
  at::Device paged_device;      // paged memory所在的设备
  
  // 量化缩放因子: shape [num_layers], 每层一个全局最大值
  c10::optional<at::Tensor> max_key_tensor;
  c10::optional<at::Tensor> max_value_tensor;
  int bins;                     // 量化的 bins 数量

  std::pair<at::Tensor, at::Tensor> reverse_one_frame(const at::Tensor& frame) {
    // 复现 Python 版 reverse_one_frame 的张量变换（基于 ATen）
    at::Tensor f = frame;
    if (f.dim() == 3) {
      f = f.unsqueeze(0); // [1, H, W, 3]
    }

    const int64_t Ff = f.size(0); // number of frames (通常1)
    const int64_t Ht = f.size(1); // 高度
    const int64_t Feat_concat = f.size(2); // 宽度 (这里把宽当成拼接的特征维)
    const int64_t B = f.size(3); // 通道数（通常为 3）

    const int64_t head_num = static_cast<int64_t>(headnum) * 2; // K 与 V 已在通道维拼接
    const int64_t feature_block = static_cast<int64_t>(headdim);

    const int64_t x = Ht / head_num;
    const int64_t y = Feat_concat / feature_block;
    const int64_t num_chunks = y;
    const int64_t length = x * y;
    const int64_t F = static_cast<int64_t>(seq_len) / length;
    const int64_t repeat_times = Ht / head_num;
    const int64_t chunk_length = F * repeat_times;

    // 维度置换与变形与 Python 版本一致
    at::Tensor t = f.permute({3, 0, 1, 2});                                   // [B, Ff, Ht, Feat]
    t = t.reshape({B, Ff, repeat_times, head_num, num_chunks, feature_block});
    t = t.reshape({B, repeat_times, head_num, num_chunks, feature_block});
    t = t.permute({0, 3, 1, 2, 4});                                           // [B, num_chunks, repeat_times, head_num, feat]
    t = t.reshape({B, num_chunks * repeat_times, head_num, feature_block});   // [B, length, head_num, feat]
    t = t.reshape({B, length, head_num * feature_block});                     // [B, length, head_num*feat]

    // 在当前设备上构造索引张量
    auto device = f.device();
    at::Tensor k_values = at::arange(num_chunks, at::TensorOptions().dtype(at::kLong).device(device));
    at::Tensor g_values = at::arange(repeat_times, at::TensorOptions().dtype(at::kLong).device(device));
    at::Tensor base_values = k_values.unsqueeze(1) * chunk_length;            // 形状 [num_chunks, 1]
    at::Tensor idxs_tensor = base_values + g_values.unsqueeze(0) * F + frame_count; // 形状 [num_chunks, repeat_times]
    idxs_tensor = idxs_tensor.flatten();                                      // 展平成一维（长度为 length）

    // 返回形状为 [batch, length, 2*headnum, headdim]
    t = t.reshape({B, length, static_cast<int64_t>(headnum) * 2, headdim});
    return {t, idxs_tensor};
  }
};

static at::Tensor buffer_to_image_tensor(GstBuffer* buf, int gpu_id) {
  // 确保当前 CUDA 设备与解码/输出使用的 gpu_id 一致
  c10::cuda::CUDAGuard device_guard(gpu_id);

  GstMapInfo map;
  if (!gst_buffer_map(buf, &map, GST_MAP_READ)) {
    throw std::runtime_error("gst_buffer_map failed");
  }

  NvBufSurface* surface = reinterpret_cast<NvBufSurface*>(map.data);
  if (!surface || surface->numFilled < 1) {
    gst_buffer_unmap(buf, &map);
    throw std::runtime_error("NvBufSurface is null or empty");
  }

  NvBufSurfaceParams& p = surface->surfaceList[0];
  if (p.dataPtr == nullptr || p.width == 0 || p.height == 0) {
    gst_buffer_unmap(buf, &map);
    throw std::runtime_error("Invalid NvBufSurfaceParams: empty data or zero size");
  }
  const int height = static_cast<int>(p.height);
  const int width  = static_cast<int>(p.width);
  const int rgb_pitch = width * 3;  // RGB 三通道

  // 关键：创建源 surface 的副本并修改其参数（模拟 Python 版本的 __init__ + update_for_rgb）
  NvBufSurface source_copy{};
  NvBufSurfaceMemSet(&source_copy, -1, -1, 0);
  source_copy.gpuId = surface->gpuId;
  source_copy.batchSize = surface->batchSize;
  source_copy.numFilled = surface->numFilled;
  source_copy.isContiguous = surface->isContiguous;
  source_copy.memType = surface->memType;

  source_copy.surfaceList = static_cast<NvBufSurfaceParams*>(calloc(1, sizeof(NvBufSurfaceParams)));
  if (!source_copy.surfaceList) {
    gst_buffer_unmap(buf, &map);
    throw std::runtime_error("Failed to allocate NvBufSurfaceParams for source_copy");
  }

  // 复制所有字段并修改 pitch 和 dataSize（模拟 Python 的 update_for_rgb）
  source_copy.surfaceList[0] = surface->surfaceList[0];
  source_copy.surfaceList[0].pitch = rgb_pitch;
  source_copy.surfaceList[0].dataSize = rgb_pitch * height;
  
  // 在目标 CUDA 设备上分配 RGB 三通道所需的内存
  auto opts = at::TensorOptions().device(at::kCUDA, gpu_id).dtype(at::kByte);
  at::Tensor dest2d = at::zeros({height, rgb_pitch}, opts);

  // 构造指向 dest 设备内存的 NvBufSurface（目标 surface）
  NvBufSurface target{};
  NvBufSurfaceMemSet(&target, -1, -1, 0);
  target.gpuId = gpu_id;
  target.batchSize = 1;
  target.numFilled = 1;
  target.isContiguous = source_copy.isContiguous;
  target.memType = source_copy.memType;

  target.surfaceList = static_cast<NvBufSurfaceParams*>(calloc(1, sizeof(NvBufSurfaceParams)));
  if (!target.surfaceList) {
    free(source_copy.surfaceList);
    gst_buffer_unmap(buf, &map);
    throw std::runtime_error("Failed to allocate NvBufSurfaceParams for target");
  }

  // 从源副本拷贝所有字段（模拟 Python 的 struct_copy_from）
  target.surfaceList[0] = source_copy.surfaceList[0];
  // 设置目标的 pitch 和 dataSize（模拟 Python 的 mem_copy_from）
  target.surfaceList[0].pitch = rgb_pitch;
  target.surfaceList[0].dataSize = rgb_pitch * height;
  target.surfaceList[0].dataPtr = reinterpret_cast<void*>(dest2d.data_ptr<uint8_t>());

  // 使用互斥锁保护NvBufSurfaceCopy（不是线程安全的）
  int ret = 0;
  {
    std::lock_guard<std::mutex> lock(nvbuf_mutex);
    ret = NvBufSurfaceCopy(&source_copy, &target); // 使用修改后的副本进行拷贝
  }
  
  free(source_copy.surfaceList);
  free(target.surfaceList);
  gst_buffer_unmap(buf, &map);
  if (ret != 0) {
    throw std::runtime_error("NvBufSurfaceCopy failed");
  }

  // dest2d 已经是 [height, width*3] 的 RGB 数据，直接 reshape 成 [H, W, 3]
  at::Tensor rgb = dest2d.reshape({height, width, 3});
  return rgb;
}

static GstPadProbeReturn on_frame_probed(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
  if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) {
    return GST_PAD_PROBE_OK;
  }
  auto* ctx = reinterpret_cast<DecodeContext*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) return GST_PAD_PROBE_OK;

  at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id); // 把 buffer 转成 CUDA uint8 张量
  auto restored = ctx->reverse_one_frame(frame);
  at::Tensor t = restored.first;   // [B, length, 2*headnum, headdim]，length为当前帧覆盖的token数
  at::Tensor idxs = at::clamp(restored.second, 0, ctx->seq_len - 1);

  // 与 Python 版本保持一致：将 uint8 转为 float16
  t = t.to(at::kHalf);

  // const int64_t feature_span = 2LL * ctx->headnum * ctx->headdim;
  int local_i = 0;
  // 循环写入 ctx->output_buffer 的每个层
  for (int layer_idx = ctx->st; layer_idx < ctx->end; ++layer_idx, ++local_i) {
    at::Tensor cur = t.index({local_i}); // [length, 2*headnum, headdim]

    // 目标缓冲区: [num_layers, 2, seq_len, headnum, headdim]
    // 需要将当前层数据变为 [2, length, headnum, headdim] 并按 js 写入 seq_len 维
    at::Tensor cur_reshaped = cur.reshape({cur.size(0), 2, ctx->headnum, ctx->headdim}); // [length, 2, H, D]
    at::Tensor cur_perm = cur_reshaped.permute({1, 0, 2, 3}).contiguous();               // [2, length, H, D]

    // 取目标视图，再 copy_
    TORCH_CHECK(ctx->output_buffer.dim() == 5, "output_buffer must be 5D [L,2,T,H,D]");
    at::Tensor dest = ctx->output_buffer.index({
        layer_idx,
        at::indexing::Slice(),
        idxs,
        at::indexing::Slice(),
        at::indexing::Slice()
    });
    dest.copy_(cur_perm);
  }

  ctx->frame_count += 1;
  return GST_PAD_PROBE_OK;
}

// 新的回调函数：直接传输到paged memory
static GstPadProbeReturn on_frame_probed_direct(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
  if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) {
    return GST_PAD_PROBE_OK;
  }
  auto* ctx = reinterpret_cast<DecodeContextDirect*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) return GST_PAD_PROBE_OK;

  // 确保当前 CUDA 设备与解码/输出使用的 gpu_id 一致
  c10::cuda::CUDAGuard device_guard(ctx->gpu_id);

  at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id);
  auto restored = ctx->reverse_one_frame(frame);
  at::Tensor t = restored.first;   // [B, length, 2*headnum, headdim]
  at::Tensor idxs = at::clamp(restored.second, 0, ctx->seq_len - 1);

  // 反量化：将 uint8 转换回原始浮点值
  // t 的形状: [num_layers, length, 2*headnum, headdim]
  // 当前 t 是 uint8 格式，需要反量化
  if (ctx->max_key_tensor.has_value() && ctx->max_value_tensor.has_value()) {
    // 将 t 转换为 float32 以便计算
    t = t.to(at::kFloat);
    
    int num_layers = t.size(0);
    const int length = t.size(1);
    
    // 获取 max_tensors，shape [num_layers]
    at::Tensor max_key = ctx->max_key_tensor.value();
    at::Tensor max_value = ctx->max_value_tensor.value();
    
    // 检查层数是否匹配，如果视频解码出的层数多于 max_tensor 的层数
    // （可能是因为视频编码时有填充），裁剪到实际的层数
    const int max_tensor_layers = std::min(max_key.size(0), max_value.size(0));
    if (num_layers > max_tensor_layers) {
      // 裁剪 t 到实际的层数
      t = t.narrow(0, 0, max_tensor_layers);
      num_layers = max_tensor_layers;
    }
    
    // 反量化公式: original = (quantized - offset) * (max_value / C)
    // 其中 offset = bins // 2 - 1, C = bins // 2 - 1
    const float C = static_cast<float>(ctx->bins / 2 - 1);
    const float offset = static_cast<float>(ctx->bins / 2 - 1);
    
    // 分别处理 key 和 value (沿着维度 1 拆分，假设前半部分是 key，后半部分是 value)
    // 注意：实际上 t 的形状是 [num_layers, length, 2*headnum, headdim]
    // 其中第三维的前 headnum 是 key，后 headnum 是 value
    
    // 重塑为 [num_layers, length, 2, headnum, headdim]
    t = t.reshape({num_layers, length, 2, ctx->headnum, ctx->headdim});
    
    // 拆分 key 和 value
    at::Tensor t_key = t.select(2, 0);  // [num_layers, length, headnum, headdim]
    at::Tensor t_value = t.select(2, 1);  // [num_layers, length, headnum, headdim]
    
    // 对每一层应用反量化
    // 注意：max_key 和 max_value 已经在 Python 端被切片为当前视频的层范围
    // 所以这里使用局部索引 layer 而不是全局索引
    for (int layer = 0; layer < num_layers; ++layer) {
      // 边界检查（使用局部索引）
      if (layer >= max_key.size(0) || layer >= max_value.size(0)) {
        throw std::runtime_error(
          "Layer index out of bounds: layer=" + std::to_string(layer) +
          ", max_key.size=" + std::to_string(max_key.size(0)) +
          ", max_value.size=" + std::to_string(max_value.size(0))
        );
      }
      
      // 获取该层的 max 值（使用局部索引）
      float max_k = max_key[layer].item<float>();
      float max_v = max_value[layer].item<float>();
      
      // 反量化 key: (quantized - offset) * (max_k / C)
      t_key[layer] = (t_key[layer] - offset) * (max_k / C);
      
      // 反量化 value: (quantized - offset) * (max_v / C)
      t_value[layer] = (t_value[layer] - offset) * (max_v / C);
    }
    
    // 重新组合 key 和 value
    t = at::stack({t_key, t_value}, 2);  // [num_layers, length, 2, headnum, headdim]
  } else {
    // 没有量化信息，直接转换
    t = t.to(at::kFloat);
    const int num_layers = t.size(0);
    const int length = t.size(1);
    t = t.reshape({num_layers, length, 2, ctx->headnum, ctx->headdim});
  }
  
  // 转换为 float16
  t = t.to(at::kHalf);

  // 准备传输的数据：需要重塑为 [num_layers, 2, length, headnum, headdim]
  // 此时 t 的形状已经是: [num_layers, length, 2, headnum, headdim]
  const int expected_layers = ctx->end - ctx->st;
  const int actual_layers = t.size(0);  // 实际解码出的层数
  const int length = t.size(1);  // 当前帧的token数
  
  // 检查实际层数是否与期望匹配
  if (actual_layers != expected_layers) {
    // std::cerr << "WARNING: Layer count mismatch. Expected " << expected_layers 
              // << " but got " << actual_layers << ". ";
    
    if (actual_layers < expected_layers) {
      // 实际层数少于期望，跳过这一帧避免错误
      // std::cerr << "Skipping this frame." << std::endl;
      return GST_PAD_PROBE_OK;
    } else {
      // 实际层数多于期望，只取前expected_layers层
      // std::cerr << "Using only first " << expected_layers << " layers." << std::endl;
      t = t.narrow(0, 0, expected_layers);
    }
  }
  
  // t 的形状已经是: [num_layers, length, 2, headnum, headdim]
  // 转置为: [num_layers, 2, length, headnum, headdim]
  at::Tensor frame_kv = t.permute({0, 2, 1, 3, 4}).contiguous();

  // 调用sparse_frame_kv_transfer kernel直接传输到paged memory
  sparse_frame_kv_transfer(
      frame_kv,
      idxs,
      ctx->kv_cache_pointers,
      ctx->slot_mapping,
      ctx->paged_device,
      ctx->page_buffer_size
  );

  ctx->frame_count += 1;
  return GST_PAD_PROBE_OK;
}

static gboolean on_eos(GstBus* bus, GstMessage* msg, gpointer user_data) {
  GMainLoop* loop = reinterpret_cast<GMainLoop*>(user_data);
  g_main_loop_quit(loop);
  return TRUE;
}

} // namespace

void decode_video_to_tensors_cpp(const std::string& video_file,
                                 at::Tensor output_buffer,
                                 int st, int end,
                                 int seq_len, int gpu_id,
                                 int headnum, int headdim) {
  TORCH_CHECK(output_buffer.is_cuda(), "output_buffer must be a CUDA tensor");
  TORCH_CHECK(output_buffer.is_contiguous(), "output_buffer must be contiguous");

  // 确保GStreamer已初始化（线程安全）
  ensure_gst_init();

  DecodeContext ctx{
      .output_buffer = output_buffer,
      .st = st,
      .end = end,
      .seq_len = seq_len,
      .gpu_id = gpu_id,
      .headnum = headnum,
      .headdim = headdim,
      .frame_count = 0};

  std::string pipeline_desc =
      std::string("filesrc location=") + video_file + " ! "
      "qtdemux ! queue ! "
      "h265parse ! queue ! "
      "nvv4l2decoder gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
      "nvvideoconvert gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
      "video/x-raw(memory:NVMM) ! queue ! "
      "fakesink name=fakesink sync=0 async=0";

  GError* err = nullptr;
  GstElement* pipeline = gst_parse_launch(pipeline_desc.c_str(), &err); // 创建pipeline
  if (!pipeline) {
    std::string msg = err ? std::string(err->message) : std::string("failed to create pipeline");
    if (err) g_error_free(err);
    throw std::runtime_error(msg);
  }

  GstElement* fakesink = gst_bin_get_by_name(GST_BIN(pipeline), "fakesink");
  if (!fakesink) {
    gst_object_unref(pipeline);
    throw std::runtime_error("failed to get fakesink");
  }
  GstPad* sink_pad = gst_element_get_static_pad(fakesink, "sink");
  gst_pad_add_probe(sink_pad, GST_PAD_PROBE_TYPE_BUFFER, on_frame_probed, &ctx, nullptr);
  gst_object_unref(sink_pad);
  gst_object_unref(fakesink);

  // 为每个线程创建独立的GMainContext以避免冲突
  GMainContext* context = g_main_context_new();
  g_main_context_push_thread_default(context);
  
  GMainLoop* loop = g_main_loop_new(context, FALSE);
  GstBus* bus = gst_element_get_bus(pipeline);
  gst_bus_add_signal_watch(bus);
  g_signal_connect(bus, "message::eos", G_CALLBACK(on_eos), loop);

  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  g_main_loop_run(loop);

  gst_element_set_state(pipeline, GST_STATE_NULL);
  g_main_loop_unref(loop);
  gst_object_unref(bus);
  gst_object_unref(pipeline);
  
  // 清理线程的GMainContext
  g_main_context_pop_thread_default(context);
  g_main_context_unref(context);
}

// 新增：直接传输到paged memory的解码函数
void decode_video_to_paged_memory_cpp(
    const std::string& video_file,
    const at::Tensor& kv_cache_pointers,
    const at::Tensor& slot_mapping,
    int st, int end,
    int seq_len, int gpu_id,
    int headnum, int headdim,
    int page_buffer_size,
    const c10::optional<at::Tensor>& max_key_tensor,
    const c10::optional<at::Tensor>& max_value_tensor) {
  
  TORCH_CHECK(kv_cache_pointers.is_cuda(), "kv_cache_pointers must be a CUDA tensor");
  TORCH_CHECK(slot_mapping.is_cuda(), "slot_mapping must be a CUDA tensor");

  // 确保GStreamer已初始化（线程安全）
  ensure_gst_init();

  // 计算 bins (假设固定为 256，可以作为参数传入)
  // 或者从 max_tensor 的存在性推断量化参数
  int bins = 256;  // 默认量化 bins

  DecodeContextDirect ctx{
      .st = st,
      .end = end,
      .seq_len = seq_len,
      .gpu_id = gpu_id,
      .headnum = headnum,
      .headdim = headdim,
      .frame_count = 0,
      .page_buffer_size = page_buffer_size,
      .kv_cache_pointers = kv_cache_pointers,
      .slot_mapping = slot_mapping,
      .paged_device = kv_cache_pointers.device(),
      .max_key_tensor = max_key_tensor,
      .max_value_tensor = max_value_tensor,
      .bins = bins
  };

  std::string pipeline_desc =
      std::string("filesrc location=") + video_file + " ! "
      "qtdemux ! queue ! "
      "h265parse ! queue ! "
      "nvv4l2decoder gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
      "nvvideoconvert gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
      "video/x-raw(memory:NVMM) ! queue ! "
      "fakesink name=fakesink sync=0 async=0";

  GError* err = nullptr;
  GstElement* pipeline = gst_parse_launch(pipeline_desc.c_str(), &err);
  if (!pipeline) {
    std::string msg = err ? std::string(err->message) : std::string("failed to create pipeline");
    if (err) g_error_free(err);
    throw std::runtime_error(msg);
  }

  GstElement* fakesink = gst_bin_get_by_name(GST_BIN(pipeline), "fakesink");
  if (!fakesink) {
    gst_object_unref(pipeline);
    throw std::runtime_error("failed to get fakesink");
  }
  GstPad* sink_pad = gst_element_get_static_pad(fakesink, "sink");
  // 使用新的回调函数
  gst_pad_add_probe(sink_pad, GST_PAD_PROBE_TYPE_BUFFER, on_frame_probed_direct, &ctx, nullptr);
  gst_object_unref(sink_pad);
  gst_object_unref(fakesink);

  // 为每个线程创建独立的GMainContext以避免冲突
  GMainContext* context = g_main_context_new();
  g_main_context_push_thread_default(context);
  
  GMainLoop* loop = g_main_loop_new(context, FALSE);
  GstBus* bus = gst_element_get_bus(pipeline);
  gst_bus_add_signal_watch(bus);
  g_signal_connect(bus, "message::eos", G_CALLBACK(on_eos), loop);

  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  g_main_loop_run(loop);

  gst_element_set_state(pipeline, GST_STATE_NULL);
  g_main_loop_unref(loop);
  gst_object_unref(bus);
  gst_object_unref(pipeline);
  
  // 清理线程的GMainContext
  g_main_context_pop_thread_default(context);
  g_main_context_unref(context);
}


