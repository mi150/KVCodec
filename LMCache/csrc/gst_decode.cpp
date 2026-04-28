// SPDX-License-Identifier: Apache-2.0

#include <gst/gst.h>
#include <gst/video/video.h>

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <stdexcept>
#include <string>
#include <mutex>
#include <atomic>
#include <chrono>

#include <semaphore.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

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

// NvBufSurfaceCopy is not thread-safe AND not process-safe.
// Use flock() on per-GPU lock files for cross-process serialization.
// flock auto-releases on process death — no stale lock problem.
static constexpr int kMaxGpuCount = 8;
static int nvbuf_lock_fd[kMaxGpuCount] = {-1, -1, -1, -1, -1, -1, -1, -1};
static std::once_flag nvbuf_lock_init_flag;

static void init_nvbuf_locks() {
  for (int i = 0; i < kMaxGpuCount; ++i) {
    char path[128];
    snprintf(path, sizeof(path), "/tmp/.lmcache_nvbuf_gpu%d.lock", i);
    int fd = open(path, O_CREAT | O_RDWR, 0666);
    if (fd < 0) {
      fprintf(stderr, "WARNING: open(%s) failed, NvBufSurfaceCopy will be unprotected on GPU %d\n", path, i);
    }
    nvbuf_lock_fd[i] = fd;
  }
}

static void nvbuf_lock(int gpu_id) {
  std::call_once(nvbuf_lock_init_flag, init_nvbuf_locks);
  int fd = nvbuf_lock_fd[gpu_id % kMaxGpuCount];
  if (fd >= 0) flock(fd, LOCK_EX);
}

static void nvbuf_unlock(int gpu_id) {
  int fd = nvbuf_lock_fd[gpu_id % kMaxGpuCount];
  if (fd >= 0) flock(fd, LOCK_UN);
}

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
  cudaStream_t decode_stream;

  std::pair<at::Tensor, at::Tensor> reverse_one_frame(const at::Tensor& frame) {
    // 基于新的 reshape 编码函数的逆向操作
    // 编码时输入: (seq_len, 2, head_num * 128)，其中 2 是 K 和 V 通道
    // 视频帧格式: (H, W, 3) = (target_group_dim, height_repeat_times * feature_dim, 3)
    
    at::Tensor f = frame;  // 输入是单帧: [H, W, 3]

    // f shape: [target_group_dim, width, 3]
    // 其中 width = height_repeat_times * feature_dim
    const int64_t target_group_dim = f.size(0);  // 800 (head_num=8) 或 2000 (head_num=32)
    const int64_t width = f.size(1);
    const int64_t C = f.size(2);  // 通道数 = 3

    // 根据 headnum 计算参数
    const int64_t head_num = static_cast<int64_t>(headnum);
    const int64_t head_dim = 128;
    const int64_t feature_dim = 128 * head_num / 8;
    const int64_t height_repeat_times = (headnum == 8) ? 5 : 2;
    const int64_t repeat_times = target_group_dim / 8;

    // 从 seq_len 计算 chunk_length 和 chunk_length_per_repeat
    // 编码时会进行 padding 使其能被整除
    int64_t padded_length = seq_len;
    if (padded_length % height_repeat_times != 0) {
      padded_length = ((padded_length / height_repeat_times) + 1) * height_repeat_times;
    }
    int64_t chunk_length = padded_length / height_repeat_times;
    if (chunk_length % repeat_times != 0) {
      chunk_length = ((chunk_length / repeat_times) + 1) * repeat_times;
    }
    const int64_t chunk_length_per_repeat = chunk_length / repeat_times;

    // 单帧解码：帧形状 (H, W, 3) = (target_group_dim, width, 3)
    // H 方向包含 repeat_times 个块，每块 8 个头
    // W 方向包含 height_repeat_times 个部分，每部分 feature_dim 个特征
    
    // Step 1: 重塑单帧数据
    // (target_group_dim, width, 3) -> (repeat_times, 8, height_repeat_times, feature_dim, 3)
    at::Tensor t = f.reshape({repeat_times, 8, height_repeat_times, feature_dim, C});
    
    // Step 2: permute 和 reshape 恢复 head 维度
    // (repeat_times, 8, height_repeat_times, feature_dim, 3) -> (3, repeat_times, height_repeat_times, 8, feature_dim)
    t = t.permute({4, 0, 2, 1, 3});  // [3, repeat_times, height_repeat_times, 8, feature_dim]
    
    // Step 3: 恢复 head_num 维度
    // (3, repeat_times, height_repeat_times, 8, feature_dim) -> (3, repeat_times, height_repeat_times, 8, head_num/8, head_dim)
    t = t.reshape({C, repeat_times, height_repeat_times, 8, head_num / 8, head_dim});
    // -> (3, repeat_times, height_repeat_times, head_num/8, 8, head_dim)
    t = t.permute({0, 1, 2, 4, 3, 5});
    // -> (3, repeat_times, height_repeat_times, head_num, head_dim)
    t = t.reshape({C, repeat_times, height_repeat_times, head_num, head_dim});

    // Step 4: 截取前 2 通道 (K 和 V)
    t = t.narrow(0, 0, 2);  // [2, repeat_times, height_repeat_times, head_num, head_dim]
    
    // Step 5: 重排为 [tokens_per_frame, 2, head_num, head_dim]
    // 每帧包含 repeat_times * height_repeat_times 个 tokens
    const int64_t tokens_per_frame = repeat_times * height_repeat_times;
    t = t.permute({1, 2, 0, 3, 4});  // [repeat_times, height_repeat_times, 2, head_num, head_dim]
    t = t.reshape({tokens_per_frame, 2, head_num, head_dim});

    // 计算当前帧对应的原始序列索引
    auto device = f.device();
    
    at::Tensor repeat_indices = at::arange(repeat_times, at::TensorOptions().dtype(at::kLong).device(device));
    at::Tensor hr_indices = at::arange(height_repeat_times, at::TensorOptions().dtype(at::kLong).device(device));
    
    // 构建索引网格 [repeat_times, height_repeat_times]
    at::Tensor r_grid = repeat_indices.unsqueeze(1);  // [repeat_times, 1]
    at::Tensor hr_grid = hr_indices.unsqueeze(0);     // [1, height_repeat_times]
    
    // 原始 length 位置 = hr * chunk_length + frame_count + r * chunk_length_per_repeat
    at::Tensor idxs_tensor = hr_grid * chunk_length + frame_count + r_grid * chunk_length_per_repeat;
    idxs_tensor = idxs_tensor.flatten();  // [tokens_per_frame]

    // 限制索引范围，避免越界
    idxs_tensor = at::clamp(idxs_tensor, 0, static_cast<int64_t>(seq_len) - 1);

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
  
  // reshape参数（来自encoder）
  int original_length;
  int head_num;
  int head_repeat_times;
  int height_repeat_times;
  int chunk_length;
  int target_group_dim;
  int repeat_times;
  int chunk_length_per_repeat;
  cudaStream_t decode_stream;

  std::pair<at::Tensor, at::Tensor> reverse_one_frame(const at::Tensor& frame) {

    // 基于新的 reshape 编码函数的逆向操作（使用回传的参数）
    // 视频帧格式: (H, W, 3) = (target_group_dim, width, 3)
    
    at::Tensor f = frame;  // 输入是单帧: [H, W, 3]

    // f shape: [target_group_dim, width, 3]
    const int64_t C = f.size(2);  // 通道数 = 3
    const int64_t width = f.size(1);
    const int64_t head_dim_val = static_cast<int64_t>(headdim);
    
    // 从参数推算 num_groups: target_group_dim = repeat_times * num_groups
    const int64_t num_groups = target_group_dim / repeat_times;
    // feature_dim 从 width 推算: width = height_repeat_times * feature_dim
    const int64_t feature_dim = width / height_repeat_times;
    
    at::Tensor t;
    
    if (head_repeat_times > 0) {
      // head_num < 8 的情况：使用 head_repeat_times 扩展
      // 编码时：view(3, length, head_num * head_repeat_times, 128 // head_repeat_times)
      
      // Step 1: 重塑单帧数据
      // (target_group_dim, width, 3) -> (repeat_times, num_groups, height_repeat_times, feature_dim, 3)
      t = f.reshape({repeat_times, num_groups, height_repeat_times, feature_dim, C});
      
      // Step 2: permute
      t = t.permute({4, 0, 2, 1, 3});  // [3, repeat_times, height_repeat_times, num_groups, feature_dim]
      
      // Step 3: 恢复 head_num 维度
      // num_groups = headnum * head_repeat_times，需要拆分
      // feature_dim = 128 / head_repeat_times，需要和 head_repeat_times 合并回 head_dim
      t = t.reshape({C, repeat_times, height_repeat_times, static_cast<int64_t>(headnum), head_repeat_times, feature_dim});
      // 合并 head_repeat_times 和 feature_dim 回到 head_dim
      t = t.reshape({C, repeat_times, height_repeat_times, static_cast<int64_t>(headnum), head_dim_val});
      
      // Step 4: 截取前 2 通道 (K 和 V)
      t = t.narrow(0, 0, 2);
      
      // Step 5: 重排为 [tokens_per_frame, 2, head_num, head_dim]
      const int64_t tokens_per_frame = repeat_times * height_repeat_times;
      t = t.permute({1, 2, 0, 3, 4});
      t = t.reshape({tokens_per_frame, 2, static_cast<int64_t>(headnum), head_dim_val});
    } else {
      // head_num >= 8 的情况
      // 编码时：view(3, length, 8, 128*head_num//8) 然后重排

      // Step 1: 重塑单帧数据
      // (target_group_dim, width, 3) -> (repeat_times, 8, height_repeat_times, feature_dim, 3)
      t = f.reshape({repeat_times, num_groups, height_repeat_times, feature_dim, C});
      
      // Step 2: permute 和 reshape 恢复 head 维度
      t = t.permute({4, 0, 2, 1, 3});  // [3, repeat_times, height_repeat_times, num_groups, feature_dim]
      
      // Step 3: 恢复 head_num 维度
      // 编码时: view(3, length, head_num//8, 8, 128) -> permute -> view(3, length, 8, 128*head_num//8)
      // 逆向: view(3, repeat_times, height_repeat_times, 8, head_num//8, 128) -> permute 
      t = t.reshape({C, repeat_times, height_repeat_times, num_groups, head_num / num_groups, head_dim_val});
      t = t.permute({0, 1, 2, 4, 3, 5});  // 交换 num_groups 和 head_num/num_groups
      t = t.reshape({C, repeat_times, height_repeat_times, static_cast<int64_t>(head_num), head_dim_val});

      // Step 4: 截取前 2 通道 (K 和 V)
      t = t.narrow(0, 0, 2);  // [2, repeat_times, height_repeat_times, head_num, head_dim]
      
      // Step 5: 重排为 [tokens_per_frame, 2, head_num, head_dim]
      const int64_t tokens_per_frame = repeat_times * height_repeat_times;
      t = t.permute({1, 2, 0, 3, 4});
      t = t.reshape({tokens_per_frame, 2, static_cast<int64_t>(head_num), head_dim_val});
    }

    // 计算当前帧对应的原始序列索引（使用回传的chunk_length和chunk_length_per_repeat）
    auto device = f.device();
    const int64_t tokens_per_frame = repeat_times * height_repeat_times;
    
    at::Tensor repeat_indices = at::arange(repeat_times, at::TensorOptions().dtype(at::kLong).device(device));
    at::Tensor hr_indices = at::arange(height_repeat_times, at::TensorOptions().dtype(at::kLong).device(device));
    
    at::Tensor r_grid = repeat_indices.unsqueeze(1);
    at::Tensor hr_grid = hr_indices.unsqueeze(0);
    
    // 使用回传的参数计算索引
    at::Tensor idxs_tensor = hr_grid * chunk_length + frame_count + r_grid * chunk_length_per_repeat;
    idxs_tensor = idxs_tensor.flatten();
    idxs_tensor = at::clamp(idxs_tensor, 0, static_cast<int64_t>(original_length) - 1);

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
  const int rgb_pitch = width * 3;  // RGB packed: width * 3 bytes per row

  // Allocate destination tensor on the target GPU
  auto opts = at::TensorOptions().device(at::kCUDA, gpu_id).dtype(at::kByte);
  at::Tensor dest2d = at::zeros({height, rgb_pitch}, opts);

  // The NVMM surface reports pitch=width (single-plane pitch) but the actual
  // data is RGB packed with dataSize = height * width * 3. On dGPU, NVMM is
  // plain CUDA device memory, so we can do a flat cudaMemcpy.
  const void* src_ptr = p.dataPtr;
  void* dst_ptr = dest2d.data_ptr<uint8_t>();
  const size_t total_bytes = static_cast<size_t>(height) * static_cast<size_t>(rgb_pitch);

  cudaError_t err = cudaMemcpy(dst_ptr, src_ptr, total_bytes, cudaMemcpyDeviceToDevice);

  gst_buffer_unmap(buf, &map);
  if (err != cudaSuccess) {
    throw std::runtime_error(
        std::string("cudaMemcpy2D failed: ") + cudaGetErrorString(err));
  }

  // dest2d is [height, width*3], reshape to [H, W, 3]
  at::Tensor rgb = dest2d.reshape({height, width, 3});
  return rgb;
}

struct DecodeContextSimple {
    at::Tensor output_buffer;  // [num_frames, H, W, 3] uint8 CUDA
    int gpu_id;
    int frame_count;
    cudaStream_t decode_stream;
};

static GstPadProbeReturn on_frame_probed_simple(
    GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
    if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER))
        return GST_PAD_PROBE_OK;

    auto* ctx = reinterpret_cast<DecodeContextSimple*>(user_data);
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buf) return GST_PAD_PROBE_OK;

    if (ctx->frame_count >= ctx->output_buffer.size(0)) {
        fprintf(stderr, "WARNING: frame_count %d exceeds output_buffer size %ld, skipping\n",
                ctx->frame_count, ctx->output_buffer.size(0));
        return GST_PAD_PROBE_OK;
    }

    at::cuda::CUDAStreamGuard stream_guard(
        at::cuda::getStreamFromExternal(ctx->decode_stream, ctx->gpu_id));

    at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id);
    ctx->output_buffer[ctx->frame_count].copy_(frame);
    ctx->frame_count += 1;

    return GST_PAD_PROBE_OK;
}

static GstPadProbeReturn on_frame_probed(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
  if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) {
    return GST_PAD_PROBE_OK;
  }
  auto* ctx = reinterpret_cast<DecodeContext*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) return GST_PAD_PROBE_OK;

  at::cuda::CUDAStreamGuard stream_guard(
      at::cuda::getStreamFromExternal(ctx->decode_stream, ctx->gpu_id));

  at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id);
  auto restored = ctx->reverse_one_frame(frame);
  at::Tensor t = restored.first;   // [tokens_per_frame, 2, head_num, headdim]
  at::Tensor idxs = restored.second;

  // 将 uint8 转为 float16
  t = t.to(at::kHalf);

  // t 的形状: [tokens_per_frame, 2, headnum, headdim]
  // 第二维的 2 是 K 和 V 通道
  // 转置为 [2, tokens_per_frame, headnum, headdim] 以匹配 output_buffer 的格式
  at::Tensor t_perm = t.permute({1, 0, 2, 3}).contiguous();  // [2, tokens_per_frame, headnum, headdim]

  // 目标缓冲区: [num_layers, 2, seq_len, headnum, headdim]
  // 对于每一层，写入相同的数据（因为每个视频文件对应单层）
  TORCH_CHECK(ctx->output_buffer.dim() == 5, "output_buffer must be 5D [L,2,T,H,D]");
  
  // 假设每个视频对应 [st, end) 范围的层，每层写入相同的 KV 数据
  for (int layer_idx = ctx->st; layer_idx < ctx->end; ++layer_idx) {
    at::Tensor dest = ctx->output_buffer.index({
        layer_idx,
        at::indexing::Slice(),
        idxs,
        at::indexing::Slice(),
        at::indexing::Slice()
    });
    dest.copy_(t_perm);
  }

  ctx->frame_count += 1;
  return GST_PAD_PROBE_OK;
}

// 新的回调函数：直接传输到paged memory
static GstPadProbeReturn on_frame_probed_direct(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
  // return GST_PAD_PROBE_OK; // 先注释掉，等后续测试稳定后再删除旧的回调函数
  if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) {
    return GST_PAD_PROBE_OK;
  }
  auto* ctx = reinterpret_cast<DecodeContextDirect*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) return GST_PAD_PROBE_OK;

  // 设置专用CUDA stream，避免使用legacy default stream (stream 0)
  at::cuda::CUDAStreamGuard stream_guard(
      at::cuda::getStreamFromExternal(ctx->decode_stream, ctx->gpu_id));

  at::Tensor frame = buffer_to_image_tensor(buf, ctx->gpu_id);
  auto restored = ctx->reverse_one_frame(frame);
  at::Tensor t = restored.first;   // [tokens_per_frame, 2, headnum, headdim]
  at::Tensor idxs = restored.second;

  // t 的形状: [tokens_per_frame, 2, headnum, headdim]
  // 第二维的 2 是 K 和 V 通道
  const int64_t tokens_per_frame = t.size(0);

  // 反量化：将 uint8 转换回原始浮点值
  if (ctx->max_key_tensor.has_value() && ctx->max_value_tensor.has_value()) {
    // 将 t 转换为 float32 以便计算
    t = t.to(at::kFloat);
    
    // 获取 max_tensors (已经在正确的 GPU 上)
    at::Tensor max_key = ctx->max_key_tensor.value();  // shape: [1] 或 [num_layers]
    at::Tensor max_value = ctx->max_value_tensor.value();
    
    // 反量化公式: original = (quantized - offset) * (max_value / C)
    const float C = static_cast<float>(ctx->bins / 2 - 1);
    const float offset = static_cast<float>(ctx->bins / 2 - 1);
    
    // t 的形状: [tokens_per_frame, 2, headnum, headdim]
    // 对于单层视频，使用对应层的 max 值
    // 使用 GPU tensor 操作来避免 .item() 触发的 CUDA 同步
    // max_key[0] 和 max_value[0] 保持在 GPU 上
    at::Tensor max_k_tensor = max_key.index({0}).reshape({1, 1, 1}) / C;
    at::Tensor max_v_tensor = max_value.index({0}).reshape({1, 1, 1}) / C;
    
    // 拆分 key 和 value
    at::Tensor t_key = t.select(1, 0);    // [tokens_per_frame, headnum, headdim]
    at::Tensor t_value = t.select(1, 1);  // [tokens_per_frame, headnum, headdim]
    
    // 反量化 - 使用广播操作，全部在 GPU 上完成
    t_key = (t_key - offset) * max_k_tensor;
    t_value = (t_value - offset) * max_v_tensor;
    
    // 重新组合: [tokens_per_frame, 2, headnum, headdim]
    t = at::stack({t_key, t_value}, 1);
  } else {
    // 没有量化信息，直接转换
    t = t.to(at::kFloat);
  }
  
  // 转换为 float16
  t = t.to(at::kHalf);

  // 准备传输的数据
  // t 的形状: [tokens_per_frame, 2, headnum, headdim]
  // 需要扩展为: [num_layers, 2, tokens_per_frame, headnum * headdim]
  const int num_layers = ctx->end - ctx->st;
  const int64_t curr_tokens_per_frame = t.size(0);
  const int64_t curr_headnum = t.size(2);
  const int64_t curr_headdim = t.size(3);
  
  // 先合并 headnum 和 headdim: [tokens_per_frame, 2, headnum * headdim]
  at::Tensor t_merged = t.view({curr_tokens_per_frame, 2, curr_headnum * curr_headdim});
  
  // 转置为 [2, tokens_per_frame, headnum * headdim]
  at::Tensor t_perm = t_merged.permute({1, 0, 2});
  
  // 扩展层维度: [num_layers, 2, tokens_per_frame, headnum * headdim]
  at::Tensor frame_kv = t_perm.unsqueeze(0).expand({num_layers, -1, -1, -1}).contiguous();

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

static gboolean on_error(GstBus* bus, GstMessage* msg, gpointer user_data) {
  GMainLoop* loop = reinterpret_cast<GMainLoop*>(user_data);
  GError* err = nullptr;
  gchar* debug_info = nullptr;
  gst_message_parse_error(msg, &err, &debug_info);
  fprintf(stderr, "GStreamer pipeline error: %s (debug: %s)\n",
          err->message, debug_info ? debug_info : "none");
  g_error_free(err);
  g_free(debug_info);
  g_main_loop_quit(loop);
  return TRUE;
}

} // namespace

// 仅用于计数的 probe，供 profile 使用
static GstPadProbeReturn on_frame_probed_count_only(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
  if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) {
    return GST_PAD_PROBE_OK;
  }
  int64_t* pcount = reinterpret_cast<int64_t*>(user_data);
  (*pcount)++;
  return GST_PAD_PROBE_OK;
}

std::string build_gst_decode_pipeline_desc(const std::string& video_file, int gpu_id) {
  return std::string("filesrc location=") + video_file + " ! "
      "qtdemux ! queue ! "
      "h265parse ! queue ! "
      "nvv4l2decoder gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
      "nvvideoconvert gpu-id=" + std::to_string(gpu_id) + " ! queue ! "
      "video/x-raw(memory:NVMM) ! queue ! "
      "fakesink name=fakesink sync=0 async=0";
}

std::pair<double, int64_t> run_gst_decode_profile(const std::string& video_file, int gpu_id) {
  ensure_gst_init();

  std::string pipeline_desc = build_gst_decode_pipeline_desc(video_file, gpu_id);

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
  int64_t frame_count = 0;
  gst_pad_add_probe(sink_pad, GST_PAD_PROBE_TYPE_BUFFER, on_frame_probed_count_only, &frame_count, nullptr);
  gst_object_unref(sink_pad);
  gst_object_unref(fakesink);

  GMainContext* context = g_main_context_new();
  g_main_context_push_thread_default(context);

  GMainLoop* loop = g_main_loop_new(context, FALSE);
  GstBus* bus = gst_element_get_bus(pipeline);
  gst_bus_add_signal_watch(bus);
  g_signal_connect(bus, "message::eos", G_CALLBACK(on_eos), loop);
  g_signal_connect(bus, "message::error", G_CALLBACK(on_error), loop);

  auto t0 = std::chrono::steady_clock::now();
  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  g_main_loop_run(loop);
  auto t1 = std::chrono::steady_clock::now();

  double duration_sec = std::chrono::duration<double>(t1 - t0).count();

  gst_element_set_state(pipeline, GST_STATE_NULL);
  g_main_loop_unref(loop);
  gst_object_unref(bus);
  gst_object_unref(pipeline);

  g_main_context_pop_thread_default(context);
  g_main_context_unref(context);

  return {duration_sec, frame_count};
}

void decode_video_to_tensors_cpp(const std::string& video_file,
                                 at::Tensor output_buffer,
                                 int st, int end,
                                 int seq_len, int gpu_id,
                                 int headnum, int headdim) {
  TORCH_CHECK(output_buffer.is_cuda(), "output_buffer must be a CUDA tensor");
  TORCH_CHECK(output_buffer.is_contiguous(), "output_buffer must be contiguous");

  // 确保GStreamer已初始化（线程安全）
  ensure_gst_init();

  cudaStream_t decode_stream;
  cudaStreamCreateWithFlags(&decode_stream, cudaStreamNonBlocking);

  DecodeContext ctx{
      .output_buffer = output_buffer,
      .st = st,
      .end = end,
      .seq_len = seq_len,
      .gpu_id = gpu_id,
      .headnum = headnum,
      .headdim = headdim,
      .frame_count = 0,
      .decode_stream = decode_stream};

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
  g_signal_connect(bus, "message::error", G_CALLBACK(on_error), loop);

  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  g_main_loop_run(loop);

  gst_element_set_state(pipeline, GST_STATE_NULL);
  cudaStreamSynchronize(decode_stream);
  cudaStreamDestroy(decode_stream);
  g_main_loop_unref(loop);
  gst_object_unref(bus);
  gst_object_unref(pipeline);

  // 清理线程的GMainContext
  g_main_context_pop_thread_default(context);
  g_main_context_unref(context);
}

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

    std::string pipeline_desc = build_gst_decode_pipeline_desc(video_file, gpu_id);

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
    gst_pad_add_probe(sink_pad, GST_PAD_PROBE_TYPE_BUFFER, on_frame_probed_simple, &ctx, nullptr);
    gst_object_unref(sink_pad);
    gst_object_unref(fakesink);

    GMainContext* context = g_main_context_new();
    g_main_context_push_thread_default(context);

    GMainLoop* loop = g_main_loop_new(context, FALSE);
    GstBus* bus = gst_element_get_bus(pipeline);
    gst_bus_add_signal_watch(bus);
    g_signal_connect(bus, "message::eos", G_CALLBACK(on_eos), loop);
    g_signal_connect(bus, "message::error", G_CALLBACK(on_error), loop);

    gst_element_set_state(pipeline, GST_STATE_PLAYING);
    g_main_loop_run(loop);

    gst_element_set_state(pipeline, GST_STATE_NULL);
    cudaStreamSynchronize(decode_stream);
    cudaStreamDestroy(decode_stream);
    g_main_loop_unref(loop);
    gst_object_unref(bus);
    gst_object_unref(pipeline);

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
    const c10::optional<at::Tensor>& max_value_tensor,
    const c10::optional<at::Tensor>& reshape_params_tensor) {
  
  TORCH_CHECK(kv_cache_pointers.is_cuda(), "kv_cache_pointers must be a CUDA tensor");
  TORCH_CHECK(slot_mapping.is_cuda(), "slot_mapping must be a CUDA tensor");

  // 确保GStreamer已初始化（线程安全）
  ensure_gst_init();
  cudaStream_t decode_stream;
  cudaStreamCreateWithFlags(&decode_stream, cudaStreamNonBlocking);

  // 计算 bins (假设固定为 256，可以作为参数传入)
  int bins = 256;  // 默认量化 bins
  
  // 从reshape_params tensor中提取参数（如果提供）
  // reshape_params_tensor 是一个 int64 tensor，shape为[8]
  // 顺序: [original_length, head_num, head_repeat_times, height_repeat_times, 
  //        chunk_length, target_group_dim, repeat_times, chunk_length_per_repeat]
  int original_length = seq_len;  // 默认值
  int head_num = headnum;
  int head_repeat_times = -1;
  int height_repeat_times = (headnum == 8) ? 5 : 2;
  int chunk_length = 0;
  int target_group_dim = (headnum <= 8) ? 800 : 2000;
  int repeat_times = target_group_dim / 8;
  int chunk_length_per_repeat = 0;
  
  if (reshape_params_tensor.has_value()) {
    at::Tensor params = reshape_params_tensor.value().cpu().contiguous();
    TORCH_CHECK(params.dim() == 1 && params.size(0) >= 8, 
                "reshape_params_tensor must be 1D with at least 8 elements");
    const int64_t* data = params.data_ptr<int64_t>();
    original_length = static_cast<int>(data[0]);
    head_num = static_cast<int>(data[1]);
    head_repeat_times = static_cast<int>(data[2]);
    height_repeat_times = static_cast<int>(data[3]);
    chunk_length = static_cast<int>(data[4]);
    target_group_dim = static_cast<int>(data[5]);
    repeat_times = static_cast<int>(data[6]);
    chunk_length_per_repeat = static_cast<int>(data[7]);
  }
  
  // 向后兼容：没有reshape_params时使用旧的计算逻辑
  if (chunk_length == 0) {
    int64_t padded_length = seq_len;
    if (padded_length % height_repeat_times != 0) {
      padded_length = ((padded_length / height_repeat_times) + 1) * height_repeat_times;
    }
    chunk_length = padded_length / height_repeat_times;
    if (chunk_length % repeat_times != 0) {
      chunk_length = ((chunk_length / repeat_times) + 1) * repeat_times;
    }
    chunk_length_per_repeat = chunk_length / repeat_times;
  }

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
      .bins = bins,
      .original_length = original_length,
      .head_num = head_num,
      .head_repeat_times = head_repeat_times,
      .height_repeat_times = height_repeat_times,
      .chunk_length = chunk_length,
      .target_group_dim = target_group_dim,
      .repeat_times = repeat_times,
      .chunk_length_per_repeat = chunk_length_per_repeat,
      .decode_stream = decode_stream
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
  g_signal_connect(bus, "message::error", G_CALLBACK(on_error), loop);

  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  g_main_loop_run(loop);

  gst_element_set_state(pipeline, GST_STATE_NULL);
  cudaStreamSynchronize(decode_stream);
  cudaStreamDestroy(decode_stream);
  g_main_loop_unref(loop);
  gst_object_unref(bus);
  gst_object_unref(pipeline);

  // 清理线程的GMainContext
  g_main_context_pop_thread_default(context);
  g_main_context_unref(context);
}