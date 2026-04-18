# KVCodec CUDA Stream Isolation & Per-GPU Lock Design

**Date**: 2026-04-18  
**Status**: Approved  
**Scope**: `LMCache/csrc/gst_decode.cpp` only (~30 lines changed)

## Problem

NVDEC hardware decoding via GStreamer blocks vLLM inference, causing TTFT/TPOT to spike. The decode pipeline was designed to be non-intrusive but in practice serializes with vLLM's compute stream.

## Root Cause

### Primary: CUDA Legacy Default Stream Serialization

In `mem_kernels.cu:730`, `sparse_frame_kv_transfer` calls:

```cpp
const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
```

The `ThreadPoolExecutor` worker threads that run `_process_single_chunk` never set a CUDA stream. So `getCurrentCUDAStream()` returns the **legacy default stream (stream 0)**.

CUDA legacy default stream has a global synchronization semantic: it synchronizes bidirectionally with all other streams on the same device. This means:
- Launching a kernel on stream 0 waits for all pending ops on other streams
- Other streams block when stream 0 has pending work

vLLM inference runs on a non-default stream. Every `sparse_frame_kv_transfer` call from a decode thread forces vLLM's inference stream to stall.

### Secondary: Global NvBufSurface Mutex

The global `nvbuf_mutex` at `gst_decode.cpp:31` serializes `NvBufSurfaceCopy` across **all** decode threads on **all** GPUs. In multi-GPU setups, decode threads targeting different GPUs contend unnecessarily. `NvBufSurfaceCopy` is not thread-safe for the same device, but operations on different GPUs are independent.

## Architecture

```
retrieve_kvcodec()
  └─ background thread (_layerwise_load_worker)
       └─ kvcodec_thread_pool.submit(_process_single_chunk)  [per video, 4-6 concurrent]
            └─ deserializer.deserialize()
                 └─ C++: decode_video_to_paged_memory_cpp()
                      └─ GStreamer pipeline (g_main_loop_run)
                           └─ on_frame_probed_direct() [per frame]
                                ├─ buffer_to_image_tensor()
                                │    └─ NvBufSurfaceCopy() ← global mutex HERE
                                └─ sparse_frame_kv_transfer() ← stream 0 HERE
```

## Solution

### Priority 1: Dedicated Non-Default CUDA Stream per Decode Call

Create a dedicated `cudaStream_t` at the start of each `decode_video_to_paged_memory_cpp` call. Store it in `DecodeContextDirect`. Use `at::cuda::CUDAStreamGuard` in the probe callback so `getCurrentCUDAStream()` returns the dedicated stream instead of stream 0. Synchronize and destroy the stream before returning.

**No Python-side changes needed**: `_process_single_chunk` already waits synchronously for the C++ function to return, and `finish_callback` fires only after all futures complete.

### Priority 2: Per-GPU NvBufSurface Mutex

Replace the single global `nvbuf_mutex` with a fixed-size array `nvbuf_mutex_per_gpu[8]`, indexed by `gpu_id`. Decode threads targeting different GPUs no longer contend. Threads on the same GPU still serialize `NvBufSurfaceCopy` as required for thread safety.

## Changes (gst_decode.cpp only)

### Change 1: Add include for CUDAStreamGuard

**File**: `gst_decode.cpp`, after line 8

```cpp
// Before:
#include <c10/cuda/CUDAGuard.h>

// After:
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>  // for getStreamFromExternal, CUDAStreamGuard
```

### Change 2: Replace global mutex with per-GPU mutex array

**File**: `gst_decode.cpp`, line 30-31

```cpp
// Before:
// NvBufSurface操作互斥锁（NvBufSurfaceCopy不是线程安全的）
static std::mutex nvbuf_mutex;

// After:
// NvBufSurface操作互斥锁（NvBufSurfaceCopy不是线程安全的）
// 按GPU分离，不同GPU的decode线程不再互相阻塞
static constexpr int kMaxGpuCount = 8;
static std::mutex nvbuf_mutex_per_gpu[kMaxGpuCount];
```

### Change 3: Add decode_stream field to DecodeContextDirect

**File**: `gst_decode.cpp`, line 137 (`DecodeContextDirect` struct)

```cpp
struct DecodeContextDirect {
  int st;
  int end;
  int seq_len;
  int gpu_id;
  int headnum;
  int headdim;
  int frame_count;
  int page_buffer_size;

  at::Tensor kv_cache_pointers;
  at::Tensor slot_mapping;
  at::Device paged_device;

  c10::optional<at::Tensor> max_key_tensor;
  c10::optional<at::Tensor> max_value_tensor;
  int bins;

  int original_length;
  int head_num;
  int head_repeat_times;
  int height_repeat_times;
  int chunk_length;
  int target_group_dim;
  int repeat_times;
  int chunk_length_per_repeat;

  cudaStream_t decode_stream;  // NEW: dedicated non-default stream

  // ... reverse_one_frame unchanged ...
};
```

### Change 4: Use CUDAStreamGuard in on_frame_probed_direct

**File**: `gst_decode.cpp`, line 396

```cpp
// Before:
c10::cuda::CUDAGuard device_guard(ctx->gpu_id);

// After:
at::cuda::CUDAStreamGuard stream_guard(
    at::cuda::getStreamFromExternal(ctx->decode_stream, ctx->gpu_id));
```

`CUDAStreamGuard` sets both the device AND the stream for the current thread scope. All subsequent `getCurrentCUDAStream()` calls — in `buffer_to_image_tensor`, tensor ops, and `sparse_frame_kv_transfer` — will return the dedicated stream instead of stream 0.

### Change 5: Use per-GPU mutex for NvBufSurfaceCopy

**File**: `gst_decode.cpp`, line 328-331

```cpp
// Before:
{
  std::lock_guard<std::mutex> lock(nvbuf_mutex);
  ret = NvBufSurfaceCopy(&source_copy, &target);
}

// After:
{
  std::lock_guard<std::mutex> lock(nvbuf_mutex_per_gpu[gpu_id % kMaxGpuCount]);
  ret = NvBufSurfaceCopy(&source_copy, &target);
}
```

### Change 6: Create stream at function entry, sync/destroy at exit

**File**: `gst_decode.cpp`, in `decode_video_to_paged_memory_cpp`

**6a. Create stream** (after line 641, before `DecodeContextDirect ctx{...}`):

```cpp
ensure_gst_init();

// Create dedicated CUDA stream to avoid legacy default stream serialization
cudaStream_t decode_stream;
cudaStreamCreate(&decode_stream);
```

**6b. Pass stream to context** (in the `DecodeContextDirect ctx{...}` initializer, line 687-710):

```cpp
DecodeContextDirect ctx{
    // ... all existing fields unchanged ...
    .chunk_length_per_repeat = chunk_length_per_repeat,
    .decode_stream = decode_stream  // NEW
};
```

**6c. Sync and destroy stream** (after `gst_element_set_state(pipeline, GST_STATE_NULL)`, line 752):

```cpp
gst_element_set_state(pipeline, GST_STATE_NULL);

// Ensure all GPU writes on the dedicated stream are complete before returning
cudaStreamSynchronize(decode_stream);
cudaStreamDestroy(decode_stream);

g_main_loop_unref(loop);
// ... rest of cleanup unchanged ...
```

## Why This Works

1. **Stream isolation**: Each decode call gets its own non-default CUDA stream. Non-default streams do NOT have the bidirectional synchronization semantic of stream 0. They can execute concurrently with vLLM's inference stream without blocking.

2. **Per-GPU lock**: `NvBufSurfaceCopy` on GPU 0 and GPU 1 are independent hardware operations. The per-GPU mutex allows them to proceed in parallel while still protecting against concurrent calls on the same GPU.

3. **No Python changes**: The C++ function is synchronous from Python's perspective. `cudaStreamSynchronize` before return ensures all GPU writes are visible when the Python caller proceeds.

4. **No changes to mem_kernels.cu**: `sparse_frame_kv_transfer` already calls `getCurrentCUDAStream()` — the `CUDAStreamGuard` in the caller makes it automatically pick up the dedicated stream.

## Test Plan

### Test 1: Stream isolation unit test
Verify that during decode, `getCurrentCUDAStream()` inside `on_frame_probed_direct` returns a non-default stream (stream handle != 0 / != `cudaStreamLegacy`).

### Test 2: No-interference benchmark
Measure vLLM inference latency (TTFT, TPOT) with and without concurrent kvcodec decode:
- Baseline: inference only, no decode
- Before fix: inference + concurrent decode (expect TTFT/TPOT spike)
- After fix: inference + concurrent decode (expect latency close to baseline)

### Test 3: Correctness test
Verify decoded KV values match reference (decode without concurrent inference load). Ensures stream isolation does not corrupt data.

### Test 4: Concurrent decode stress test
Run N parallel decode threads simultaneously, verify no deadlock, no CUDA errors, and all KV values are correct.

## Files Changed

| File | Change |
|------|--------|
| `LMCache/csrc/gst_decode.cpp` | 6 changes: add include, per-GPU mutex array, `decode_stream` field in `DecodeContextDirect`, `CUDAStreamGuard` in `on_frame_probed_direct`, per-GPU lock in `buffer_to_image_tensor`, create/sync/destroy stream in `decode_video_to_paged_memory_cpp` |

## Files Added

| File | Purpose |
|------|---------|
| `LMCache/tests/test_stream_isolation.py` | Tests 1–4 above |

## Estimated Diff Size

~30 lines changed in `gst_decode.cpp`. No other files modified.
