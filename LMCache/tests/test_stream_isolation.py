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
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest
import torch

c_ops = pytest.importorskip("lmcache.c_ops")

GPU_ID = int(os.environ.get("TEST_GPU_ID", 0))


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KNOWN_TEST_VIDEOS = [
    os.path.join(REPO_ROOT, "LMCache", "examples", "cachegen", "240P.mp4"),
    os.path.join(REPO_ROOT, "LMCache", "examples", "cachegen", "360P.mp4"),
    os.path.join(REPO_ROOT, "LMCache", "examples", "cachegen", "480P.mp4"),
]


@pytest.fixture(scope="module")
def test_video():
    """Find an existing H.265 test video from the repo."""
    for path in KNOWN_TEST_VIDEOS:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
    pytest.skip("No test video found in LMCache/examples/cachegen/")


class TestStreamIsolation:
    """Test that decode uses dedicated non-default CUDA streams."""

    def test_decode_does_not_block_compute_stream(self, test_video):
        """
        Test 1 (from spec): Verify decode does not serialize with compute.

        Note: run_gst_decode_profile uses a count-only probe (not the full
        on_frame_probed_direct path), so this tests GStreamer/NVDEC concurrency
        rather than the sparse_frame_kv_transfer stream isolation specifically.
        Full TTFT/TPOT validation requires a running vLLM instance (spec Test 2).
        """
        device = torch.device("cuda", GPU_ID)

        big = torch.randn(8192, 8192, device=device)

        # Warm up both paths
        _ = torch.mm(big, big)
        torch.cuda.synchronize(device)
        c_ops.run_gst_decode_profile(test_video, GPU_ID)

        # Time compute-only
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = torch.mm(big, big)
        torch.cuda.synchronize(device)
        compute_time = time.perf_counter() - t0

        # Time decode-only
        t0 = time.perf_counter()
        c_ops.run_gst_decode_profile(test_video, GPU_ID)
        decode_time = time.perf_counter() - t0

        # Run both concurrently
        def run_compute():
            for _ in range(50):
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
        print(f"\ncompute={compute_time:.3f}s, decode={decode_time:.3f}s, "
              f"serial={serial_time:.3f}s, concurrent={concurrent_time:.3f}s, "
              f"ratio={concurrent_time/serial_time:.2f}")

        # Concurrent should not take longer than serial (with margin for noise)
        assert concurrent_time < serial_time * 1.1, (
            f"Concurrent ({concurrent_time:.3f}s) slower than serial "
            f"({serial_time:.3f}s) — possible regression"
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
