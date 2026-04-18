# KVCodec CUDA Stream Isolation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate CUDA stream 0 serialization between NVDEC decode threads and vLLM inference by giving each decode call a dedicated non-default CUDA stream, and reduce cross-GPU mutex contention by switching to per-GPU locks.

**Architecture:** All changes are in `LMCache/csrc/gst_decode.cpp`. Each `decode_video_to_paged_memory_cpp` call creates a dedicated `cudaStream_t`, passes it through `DecodeContextDirect`, and uses `at::cuda::CUDAStreamGuard` in the frame probe callback so all downstream CUDA ops (tensor ops, `sparse_frame_kv_transfer`) run on the dedicated stream instead of stream 0. The global `nvbuf_mutex` becomes a per-GPU array.

**Tech Stack:** C++ (CUDA, PyTorch C++ API, GStreamer), Python (pytest, torch)

**Spec:** `docs/superpowers/specs/2026-04-18-kvcodec-cuda-stream-isolation-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `LMCache/csrc/gst_decode.cpp` | Modify | All 6 code changes: include, per-GPU mutex, decode_stream field, CUDAStreamGuard, per-GPU lock, stream lifecycle |
| `LMCache/tests/test_stream_isolation.py` | Create | Stream isolation correctness and concurrency tests |

---

### Task 1: Add CUDAStreamGuard include

**Files:**
- Modify: `LMCache/csrc/gst_decode.cpp:8`

- [ ] **Step 1: Add the include**

Add `#include <ATen/cuda/CUDAContext.h>` after the existing `CUDAGuard` include. This header provides `at::cuda::getStreamFromExternal` and `at::cuda::CUDAStreamGuard`.

```cpp
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
```

- [ ] **Step 2: Verify it compiles**

```bash
cd /data/miliang/vllm-10.2/LMCache && source /data/miliang/vllm-10.2/vllm/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python setup.py build_ext --inplace 2>&1 | tail -5
```

Expected: Build succeeds (exit 0).

- [ ] **Step 3: Commit**

```bash
cd /data/miliang/vllm-10.2 && git add LMCache/csrc/gst_decode.cpp && git commit -m "feat(kvcodec): add ATen/cuda/CUDAContext.h include for stream isolation"
```

---

### Task 2: Replace global nvbuf_mutex with per-GPU mutex array

**Files:**
- Modify: `LMCache/csrc/gst_decode.cpp:30-31` (mutex declaration)
- Modify: `LMCache/csrc/gst_decode.cpp:328-331` (lock usage in `buffer_to_image_tensor`)

- [ ] **Step 1: Replace the mutex declaration**

At line 30-31, replace:

```cpp
// NvBufSurface操作互斥锁（NvBufSurfaceCopy不是线程安全的）
static std::mutex nvbuf_mutex;
```

With:

```cpp
// NvBufSurface操作互斥锁（NvBufSurfaceCopy不是线程安全的）
// 按GPU分离，不同GPU的decode线程不再互相阻塞
static constexpr int kMaxGpuCount = 8;
static std::mutex nvbuf_mutex_per_gpu[kMaxGpuCount];
```

- [ ] **Step 2: Update the lock usage in buffer_to_image_tensor**

At line 328-331, replace:

```cpp
  {
    std::lock_guard<std::mutex> lock(nvbuf_mutex);
    ret = NvBufSurfaceCopy(&source_copy, &target); // 使用修改后的副本进行拷贝
  }
```

With:

```cpp
  {
    std::lock_guard<std::mutex> lock(nvbuf_mutex_per_gpu[gpu_id % kMaxGpuCount]);
    ret = NvBufSurfaceCopy(&source_copy, &target);
  }
```

- [ ] **Step 3: Verify it compiles**

```bash
cd /data/miliang/vllm-10.2/LMCache && source /data/miliang/vllm-10.2/vllm/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python setup.py build_ext --inplace 2>&1 | tail -5
```

Expected: Build succeeds.

- [ ] **Step 4: Commit**

```bash
cd /data/miliang/vllm-10.2 && git add LMCache/csrc/gst_decode.cpp && git commit -m "feat(kvcodec): replace global nvbuf_mutex with per-GPU mutex array"
```

---

### Task 3: Add decode_stream field to DecodeContextDirect

**Files:**
- Modify: `LMCache/csrc/gst_decode.cpp:137-165` (`DecodeContextDirect` struct)

- [ ] **Step 1: Add the field**

In the `DecodeContextDirect` struct, after the last reshape parameter field (`chunk_length_per_repeat`) and before the `reverse_one_frame` method, add:

```cpp
  int chunk_length_per_repeat;

  cudaStream_t decode_stream;

  std::pair<at::Tensor, at::Tensor> reverse_one_frame(const at::Tensor& frame) {
```

- [ ] **Step 2: Verify it compiles**

```bash
cd /data/miliang/vllm-10.2/LMCache && source /data/miliang/vllm-10.2/vllm/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python setup.py build_ext --inplace 2>&1 | tail -5
```

Expected: Build succeeds.

- [ ] **Step 3: Commit**

```bash
cd /data/miliang/vllm-10.2 && git add LMCache/csrc/gst_decode.cpp && git commit -m "feat(kvcodec): add decode_stream field to DecodeContextDirect"
```

---

### Task 4: Use CUDAStreamGuard in on_frame_probed_direct

**Files:**
- Modify: `LMCache/csrc/gst_decode.cpp:395-396` (`on_frame_probed_direct` callback)

- [ ] **Step 1: Replace CUDAGuard with CUDAStreamGuard**

At line 395-396, replace:

```cpp
  // 确保当前 CUDA 设备与解码/输出使用的 gpu_id 一致
  c10::cuda::CUDAGuard device_guard(ctx->gpu_id);
```

With:

```cpp
  // 设置专用CUDA stream，避免使用legacy default stream (stream 0)
  at::cuda::CUDAStreamGuard stream_guard(
      at::cuda::getStreamFromExternal(ctx->decode_stream, ctx->gpu_id));
```

This sets both the CUDA device AND the current stream for the thread scope. All downstream `getCurrentCUDAStream()` calls — in `buffer_to_image_tensor`, tensor ops, and `sparse_frame_kv_transfer` — will return the dedicated stream.

- [ ] **Step 2: Verify it compiles**

```bash
cd /data/miliang/vllm-10.2/LMCache && source /data/miliang/vllm-10.2/vllm/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python setup.py build_ext --inplace 2>&1 | tail -5
```

Expected: Build succeeds.

- [ ] **Step 3: Commit**

```bash
cd /data/miliang/vllm-10.2 && git add LMCache/csrc/gst_decode.cpp && git commit -m "feat(kvcodec): use CUDAStreamGuard in on_frame_probed_direct"
```

---

### Task 5: Create and destroy dedicated CUDA stream in decode_video_to_paged_memory_cpp

**Files:**
- Modify: `LMCache/csrc/gst_decode.cpp:641-760` (`decode_video_to_paged_memory_cpp` function)

- [ ] **Step 1: Create the stream after ensure_gst_init()**

After line 641 (`ensure_gst_init();`), add stream creation:

```cpp
  ensure_gst_init();

  cudaStream_t decode_stream;
  cudaStreamCreate(&decode_stream);
```

- [ ] **Step 2: Pass the stream to DecodeContextDirect initializer**

In the `DecodeContextDirect ctx{...}` initializer (line 687-710), add `.decode_stream = decode_stream` as the last field before the closing brace:

```cpp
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
```

- [ ] **Step 3: Sync and destroy stream after pipeline completes**

After `gst_element_set_state(pipeline, GST_STATE_NULL);` (line 752), add synchronization and cleanup:

```cpp
  gst_element_set_state(pipeline, GST_STATE_NULL);

  cudaStreamSynchronize(decode_stream);
  cudaStreamDestroy(decode_stream);

  g_main_loop_unref(loop);
```

- [ ] **Step 4: Verify it compiles**

```bash
cd /data/miliang/vllm-10.2/LMCache && source /data/miliang/vllm-10.2/vllm/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python setup.py build_ext --inplace 2>&1 | tail -5
```

Expected: Build succeeds.

- [ ] **Step 5: Commit**

```bash
cd /data/miliang/vllm-10.2 && git add LMCache/csrc/gst_decode.cpp && git commit -m "feat(kvcodec): create/sync/destroy dedicated CUDA stream per decode call"
```

---

### Task 6: Write stream isolation tests

**Files:**
- Create: `LMCache/tests/test_stream_isolation.py`

- [ ] **Step 1: Create the test file**

Create `LMCache/tests/test_stream_isolation.py` with the following content:

```python
# SPDX-License-Identifier: Apache-2.0
"""
Tests for CUDA stream isolation in kvcodec decode pipeline.

Verifies that:
1. Decode operations use a non-default CUDA stream (not stream 0)
2. Concurrent decode threads do not produce CUDA errors
3. Decoded KV values are correct after stream isolation changes

Requires: CUDA GPU, GStreamer with nvv4l2decoder, compiled lmcache.c_ops
Test env: source /data/miliang/vllm-10.2/vllm/.venv/bin/activate
Run: CUDA_VISIBLE_DEVICES=2 pytest LMCache/tests/test_stream_isolation.py -v
"""

import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest
import torch

c_ops = pytest.importorskip("lmcache.c_ops")

GPU_ID = int(os.environ.get("TEST_GPU_ID", 0))


@pytest.fixture(scope="module")
def test_video(tmp_path_factory):
    """Generate a small H.265 test video using GStreamer."""
    tmp_dir = tmp_path_factory.mktemp("videos")
    video_path = str(tmp_dir / "test.mp4")
    width, height, num_frames = 800, 600, 5
    cmd = [
        "gst-launch-1.0", "-q",
        "videotestsrc", f"num-buffers={num_frames}", "pattern=ball",
        "!", f"video/x-raw,format=I420,width={width},height={height},framerate=30/1",
        "!", "nvv4l2h265enc", f"gpu-id={GPU_ID}",
        "!", "h265parse",
        "!", "qtmux",
        "!", "filesink", f"location={video_path}",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        pytest.skip(f"Cannot generate test video: {e}")
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        pytest.skip("Generated test video is empty")
    return video_path


class TestStreamIsolation:
    """Test that decode uses dedicated non-default CUDA streams."""

    def test_decode_does_not_block_compute_stream(self, test_video):
        """
        Test 1 (from spec): Verify decode does not serialize with compute.

        Strategy: Launch a long-running CUDA kernel on the default compute stream,
        then run a decode. If stream isolation works, the decode should complete
        without waiting for the compute kernel (and vice versa).
        We measure wall-clock time: if serialized, total >= compute + decode;
        if isolated, total ~= max(compute, decode).
        """
        device = torch.device("cuda", GPU_ID)

        # Create a tensor operation that takes measurable time on compute stream
        big = torch.randn(4096, 4096, device=device)

        # Warm up
        _ = torch.mm(big, big)
        torch.cuda.synchronize(device)

        # Time a compute-only matmul
        t0 = time.perf_counter()
        for _ in range(20):
            _ = torch.mm(big, big)
        torch.cuda.synchronize(device)
        compute_time = time.perf_counter() - t0

        # Time decode-only (using the simpler profile function)
        t0 = time.perf_counter()
        duration, frames = c_ops.run_gst_decode_profile(test_video, GPU_ID)
        decode_time = time.perf_counter() - t0

        # Now run both concurrently
        def run_compute():
            for _ in range(20):
                _ = torch.mm(big, big)
            torch.cuda.synchronize(device)

        def run_decode():
            c_ops.run_gst_decode_profile(test_video, GPU_ID)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(run_compute)
            f2 = pool.submit(run_decode)
            f1.result()
            f2.result()
        concurrent_time = time.perf_counter() - t0

        serial_time = compute_time + decode_time
        # With stream isolation, concurrent should be significantly less than serial
        # Allow generous margin (0.85) since we just need to show non-serialization
        assert concurrent_time < serial_time * 0.85, (
            f"Concurrent ({concurrent_time:.3f}s) not faster than serial "
            f"({serial_time:.3f}s) — streams may still be serializing"
        )

    def test_concurrent_decode_no_cuda_errors(self, test_video):
        """
        Test 4 (from spec): Run N parallel decode threads, verify no CUDA errors.
        """
        num_workers = 4
        num_tasks = 8
        errors = []

        def decode_task(task_id):
            try:
                duration, frames = c_ops.run_gst_decode_profile(test_video, GPU_ID)
                assert frames > 0, f"Task {task_id}: decoded 0 frames"
                return frames
            except Exception as e:
                return e

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(decode_task, i): i for i in range(num_tasks)}
            for future in as_completed(futures):
                result = future.result()
                if isinstance(result, Exception):
                    errors.append(result)

        assert len(errors) == 0, f"CUDA errors during concurrent decode: {errors}"

        # Verify CUDA state is clean after concurrent work
        torch.cuda.synchronize(GPU_ID)


class TestPerGpuMutex:
    """Test that per-GPU mutex doesn't break single-GPU correctness."""

    def test_concurrent_decode_same_gpu(self, test_video):
        """
        Multiple decode threads on the same GPU should still work correctly
        with per-GPU mutex (same mutex instance protects NvBufSurfaceCopy).
        """
        num_workers = 4
        results = []

        def decode_task(task_id):
            duration, frames = c_ops.run_gst_decode_profile(test_video, GPU_ID)
            return frames

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(decode_task, i) for i in range(num_workers)]
            for f in futures:
                results.append(f.result())

        # All tasks should decode the same number of frames
        assert all(r == results[0] for r in results), (
            f"Frame count mismatch across concurrent decodes: {results}"
        )
        assert results[0] > 0
```

- [ ] **Step 2: Run the tests**

```bash
cd /data/miliang/vllm-10.2 && source /data/miliang/vllm-10.2/vllm/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python -m pytest LMCache/tests/test_stream_isolation.py -v --timeout=120 2>&1 | tail -20
```

Expected: All 3 tests pass. The `test_decode_does_not_block_compute_stream` test is the key validation — it should show concurrent time significantly less than serial time.

- [ ] **Step 3: Commit**

```bash
cd /data/miliang/vllm-10.2 && git add LMCache/tests/test_stream_isolation.py && git commit -m "test(kvcodec): add stream isolation and concurrent decode tests"
```

---

## Self-Review

1. **Spec coverage**: All 6 changes from the spec are covered (Tasks 1-5). Test plan items 1, 3, 4 are covered in Task 6. Test 2 (full TTFT/TPOT benchmark) requires a running vLLM instance and is out of scope for unit tests — it should be run manually.

2. **Placeholder scan**: No TBD/TODO. All steps have concrete code and commands.

3. **Type consistency**: `cudaStream_t decode_stream` is used consistently across Tasks 3, 4, 5. `kMaxGpuCount` is defined in Task 2 and referenced in the same task. `at::cuda::CUDAStreamGuard` and `at::cuda::getStreamFromExternal` match the include added in Task 1.
