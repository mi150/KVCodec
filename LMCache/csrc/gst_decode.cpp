// SPDX-License-Identifier: Apache-2.0

#include <gst/gst.h>
#include <gst/video/video.h>

#include <torch/extension.h>

#include <stdexcept>
#include <string>
#include <mutex>
#include <atomic>

// DeepStream NvBufSurface
#include <nvbufsurface.h>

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

    const int64_t Ff = f.size(0);
    const int64_t Ht = f.size(1);
    const int64_t Feat_concat = f.size(2);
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
  const int height = static_cast<int>(p.height);
  const int width  = static_cast<int>(p.width);

  // 在目标 CUDA 设备上分配目标张量（RGBA 四通道，便于与 NVMM RGBA 对齐）
  auto opts = at::TensorOptions().device(at::kCUDA, gpu_id).dtype(at::kByte);
  at::Tensor dest = at::zeros({height, width, 4}, opts);

  // 构造指向 dest 设备内存的 NvBufSurface
  NvBufSurface target{};
  NvBufSurfaceMemSet(&target, -1, -1, 0);
  target.gpuId = surface->gpuId;
  target.batchSize = 1;
  target.numFilled = 1;
  target.isContiguous = surface->isContiguous;
  target.memType = surface->memType;

  target.surfaceList = static_cast<NvBufSurfaceParams*>(calloc(1, sizeof(NvBufSurfaceParams)));
  target.surfaceList[0] = p; // 按值拷贝 NvBufSurfaceParams
  target.surfaceList[0].width  = width;
  target.surfaceList[0].height = height;
  // 统一使用 PITCH 布局的 RGBA（4 通道）格式
  target.surfaceList[0].layout = NVBUF_LAYOUT_PITCH;
  target.surfaceList[0].colorFormat = NVBUF_COLOR_FORMAT_RGBA;
  target.surfaceList[0].pitch  = width * 4;
  target.surfaceList[0].dataPtr = reinterpret_cast<void*>(dest.data_ptr<uint8_t>());
  target.surfaceList[0].dataSize = target.surfaceList[0].pitch * height;

  // 使用互斥锁保护NvBufSurfaceCopy（不是线程安全的）
  int ret;
  {
    std::lock_guard<std::mutex> lock(nvbuf_mutex);
    ret = NvBufSurfaceCopy(surface, &target);
  }
  
  free(target.surfaceList);
  gst_buffer_unmap(buf, &map);
  if (ret != 0) {
    throw std::runtime_error("NvBufSurfaceCopy failed");
  }

  // 返回前三个通道（RGB）
  return dest.index({"...", at::indexing::Slice(0, 3)});
}

static GstPadProbeReturn on_frame_probed(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
  if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) {
    return GST_PAD_PROBE_OK;
  }
  auto* ctx = reinterpret_cast<DecodeContext*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) return GST_PAD_PROBE_OK;

  at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id);
  auto restored = ctx->reverse_one_frame(frame);
  at::Tensor t = restored.first;   // [B, length, 2*headnum, headdim]，length为当前帧覆盖的token数
  at::Tensor idxs = at::clamp(restored.second, 0, ctx->seq_len - 1);

  // 与 Python 版本保持一致：将 uint8 转为 float16
  t = t.to(at::kHalf);

  // const int64_t feature_span = 2LL * ctx->headnum * ctx->headdim;
  int local_i = 0;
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
      "nvvideoconvert gpu-id=" + std::to_string(gpu_id) + " ! "
      "video/x-raw(memory:NVMM), format=RGBA ! queue ! "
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


