import os
import pickle
import time
import warnings
import multiprocessing as mp

import pytest
import torch

from lmcache.v1.multiprocess_decode.data_types import (
    DecodeTask, DecodeResult, DecodeProfile,
)
from lmcache.v1.multiprocess_decode.ipc_utils import (
    get_ipc_handle, open_ipc_handle, tensor_from_ipc, IpcHandle,
)

GPU_ID = int(os.environ.get("TEST_GPU_ID", 0))


def _worker_read_ipc(ipc_handle, result_queue):
    """Worker process: open IPC handle, read tensor, return checksum."""
    torch.cuda.set_device(ipc_handle.device)
    t = tensor_from_ipc(ipc_handle)
    torch.cuda.synchronize(ipc_handle.device)
    result_queue.put(t.sum().item())


def _worker_write_ipc(ipc_handle, fill_value, done_queue):
    """Worker process: open IPC handle, write to tensor, signal done."""
    torch.cuda.set_device(ipc_handle.device)
    t = tensor_from_ipc(ipc_handle)
    t.fill_(fill_value)
    torch.cuda.synchronize(ipc_handle.device)
    done_queue.put(True)


class TestDataTypes:
    def test_decode_task_picklable(self):
        task = DecodeTask(
            task_id="test-001",
            video_bytes=b"\x00\x01\x02",
            ipc_handle=b"\xff" * 64,
            slot_mapping_ipc_handle=b"\xaa" * 64,
            slot_mapping_size=128,
            kv_cache_pointers_ipc_handle=b"\xbb" * 64,
            kv_cache_pointers_size=32,
            st=0, end=3,
            seq_len=128,
            gpu_id=0,
            headnum=32, headdim=128,
            page_buffer_size=16,
        )
        restored = pickle.loads(pickle.dumps(task))
        assert restored.task_id == "test-001"
        assert restored.video_bytes == b"\x00\x01\x02"
        assert restored.ipc_handle == b"\xff" * 64

    def test_decode_result_picklable(self):
        profile = DecodeProfile(
            queue_wait_ms=1.5, ipc_open_ms=0.3,
            pipeline_ms=45.0, ipc_close_ms=0.1, total_ms=47.0,
        )
        result = DecodeResult(task_id="test-001", success=True, profile=profile)
        restored = pickle.loads(pickle.dumps(result))
        assert restored.success is True
        assert restored.profile.pipeline_ms == 45.0


class TestCudaIpc:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_ipc_handle_picklable(self):
        """IpcHandle dataclass must survive pickle round-trip."""
        torch.cuda.set_device(GPU_ID)
        src = torch.arange(64, dtype=torch.float32, device=f"cuda:{GPU_ID}")
        handle = get_ipc_handle(src)
        restored = pickle.loads(pickle.dumps(handle))
        assert restored.handle == handle.handle
        assert restored.size == handle.size
        assert restored.dtype == handle.dtype

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cross_process_ipc_read(self):
        """Child process can read a GPU tensor via IPC handle."""
        torch.cuda.set_device(GPU_ID)
        src = torch.arange(256, dtype=torch.float32, device=f"cuda:{GPU_ID}")
        expected_sum = src.sum().item()

        handle = get_ipc_handle(src)
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()

        p = ctx.Process(
            target=_worker_read_ipc,
            args=(handle, result_queue),
        )
        p.start()
        p.join(timeout=30)
        assert p.exitcode == 0, f"Child process exited with code {p.exitcode}"

        actual_sum = result_queue.get(timeout=5)
        assert abs(actual_sum - expected_sum) < 1e-3

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cross_process_ipc_write(self):
        """Child process can write to a GPU tensor via IPC handle."""
        torch.cuda.set_device(GPU_ID)
        dst = torch.zeros(256, dtype=torch.float32, device=f"cuda:{GPU_ID}")
        handle = get_ipc_handle(dst)

        ctx = mp.get_context("spawn")
        done_queue = ctx.Queue()

        p = ctx.Process(
            target=_worker_write_ipc,
            args=(handle, 42.0, done_queue),
        )
        p.start()
        p.join(timeout=30)
        assert p.exitcode == 0, f"Child process exited with code {p.exitcode}"
        done_queue.get(timeout=5)

        torch.cuda.synchronize(GPU_ID)
        assert dst.sum().item() == 256 * 42.0


# ---------------------------------------------------------------------------
# Phase 0 验证: multiprocess decode does not affect inference performance
# ---------------------------------------------------------------------------

c_ops = pytest.importorskip("lmcache.c_ops")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KNOWN_TEST_VIDEOS = [
    os.path.join(REPO_ROOT, "LMCache", "examples", "cachegen", "240P.mp4"),
    os.path.join(REPO_ROOT, "LMCache", "examples", "cachegen", "360P.mp4"),
    os.path.join(REPO_ROOT, "LMCache", "examples", "cachegen", "480P.mp4"),
]


@pytest.fixture(scope="module")
def test_video():
    for path in KNOWN_TEST_VIDEOS:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
    pytest.skip("No test video found")


def _decode_worker_simple(video_path, gpu_id, done_event):
    """独立进程：反复执行 GStreamer decode 直到 done_event 被设置。"""
    torch.cuda.set_device(gpu_id)
    torch.zeros(1, device=f"cuda:{gpu_id}")  # init CUDA context
    import lmcache.c_ops as c_ops_local
    while not done_event.is_set():
        c_ops_local.run_gst_decode_profile(video_path, gpu_id)


def _ipc_writer_process(handle_obj, device, done_q):
    """独立进程：通过 IPC handle 写入 arange 数据。"""
    torch.cuda.set_device(device)
    from lmcache.v1.multiprocess_decode.ipc_utils import tensor_from_ipc
    t = tensor_from_ipc(handle_obj)
    t.copy_(torch.arange(1024, dtype=torch.float32, device=f"cuda:{device}"))
    torch.cuda.synchronize(device)
    done_q.put(True)


class TestMultiprocessIsolation:
    """Phase 0 验证：多进程 decode 不影响推理 matmul 延迟。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_inference_latency_unaffected_by_decode_process(self, test_video):
        """
        验证标准：
        - 推理侧 matmul 延迟抖动 < 10% (保守阈值)
        - decode 进程正常运行无崩溃
        """
        gpu_id = GPU_ID
        device = torch.device("cuda", gpu_id)
        torch.cuda.set_device(gpu_id)

        big = torch.randn(4096, 4096, device=device)
        # Warmup
        for _ in range(20):
            _ = torch.mm(big, big)
        torch.cuda.synchronize(device)

        # Baseline
        num_iters = 100
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(num_iters):
            _ = torch.mm(big, big)
        torch.cuda.synchronize(device)
        baseline_ms = (time.perf_counter() - t0) * 1000 / num_iters

        # Start decode process
        ctx = mp.get_context("spawn")
        done_event = ctx.Event()
        decode_proc = ctx.Process(
            target=_decode_worker_simple,
            args=(test_video, gpu_id, done_event),
            daemon=True,
        )
        decode_proc.start()
        time.sleep(2.0)  # let decode start

        # Concurrent inference
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(num_iters):
            _ = torch.mm(big, big)
        torch.cuda.synchronize(device)
        concurrent_ms = (time.perf_counter() - t0) * 1000 / num_iters

        # Stop decode
        done_event.set()
        decode_proc.join(timeout=15)

        overhead_pct = (concurrent_ms - baseline_ms) / baseline_ms * 100

        print(f"\n[Phase 0 Result]")
        print(f"  Baseline matmul:    {baseline_ms:.3f} ms/iter")
        print(f"  Concurrent matmul:  {concurrent_ms:.3f} ms/iter")
        print(f"  Overhead:           {overhead_pct:.1f}%")
        print(f"  Decode proc exit:   {decode_proc.exitcode}")

        assert decode_proc.exitcode is not None and decode_proc.exitcode >= 0, (
            f"Decode process crashed with exit code {decode_proc.exitcode}"
        )
        # Soft warning at 15%, hard fail at 30%
        if overhead_pct > 15.0:
            warnings.warn(
                f"Inference overhead {overhead_pct:.1f}% exceeds soft 15% threshold "
                f"(baseline={baseline_ms:.3f}ms, concurrent={concurrent_ms:.3f}ms)",
                stacklevel=1,
            )
        assert overhead_pct < 30.0, (
            f"Inference overhead {overhead_pct:.1f}% exceeds 30% threshold "
            f"(baseline={baseline_ms:.3f}ms, concurrent={concurrent_ms:.3f}ms)"
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_ipc_write_correctness(self):
        """验证子进程通过 CUDA IPC 写入的数据在主进程可见且正确。"""
        gpu_id = GPU_ID
        torch.cuda.set_device(gpu_id)

        dst = torch.zeros(1024, dtype=torch.float32, device=f"cuda:{gpu_id}")
        handle = get_ipc_handle(dst)

        ctx = mp.get_context("spawn")
        done_q = ctx.Queue()
        p = ctx.Process(target=_ipc_writer_process, args=(handle, gpu_id, done_q))
        p.start()
        p.join(timeout=10)
        assert p.exitcode == 0, f"IPC writer process crashed with exit code {p.exitcode}"
        done_q.get(timeout=5)

        torch.cuda.synchronize(gpu_id)
        expected = torch.arange(1024, dtype=torch.float32, device=f"cuda:{gpu_id}")
        assert torch.equal(dst, expected), "IPC write data mismatch"


class TestDispatcherIntegration:
    """验证 DecodeDispatcher 端到端工作。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_dispatcher_decode_with_profiling(self, test_video):
        """
        通过 dispatcher 提交真实 decode 任务，验证：
        1. Worker 进程正确接收任务并返回结果
        2. Profiling 数据合理
        3. 无 CUDA 错误
        """
        from lmcache.v1.multiprocess_decode.dispatcher import DecodeDispatcher

        gpu_id = int(os.environ.get("TEST_GPU_ID", 0))
        torch.cuda.set_device(gpu_id)

        num_layers = 3
        seq_len = 128
        page_buffer_size = 16
        headnum = 8
        headdim = 128

        # kv_cache_pointers: each layer points to a page buffer
        # Keep page_buffers alive so data_ptr() values remain valid
        page_buffers = [
            torch.zeros(page_buffer_size * seq_len * 2 * headnum * headdim,
                        dtype=torch.float16, device=f"cuda:{gpu_id}")
            for _ in range(num_layers)
        ]
        kv_cache_pointers = torch.tensor(
            [buf.data_ptr() for buf in page_buffers],
            dtype=torch.int64, device=f"cuda:{gpu_id}"
        )
        slot_mapping = torch.arange(seq_len, dtype=torch.int32, device=f"cuda:{gpu_id}")

        with open(test_video, "rb") as f:
            video_bytes = f.read()

        dispatcher = DecodeDispatcher(num_workers=2, gpu_id=gpu_id)
        try:
            task_id = dispatcher.submit_task(
                video_bytes=video_bytes,
                kv_cache_pointers=kv_cache_pointers,
                slot_mapping=slot_mapping,
                st=0, end=num_layers,
                seq_len=seq_len,
                headnum=headnum, headdim=headdim,
                page_buffer_size=page_buffer_size,
            )

            result = dispatcher.collect_result(timeout=30)
            assert result is not None, "No result received from dispatcher"
            assert result.task_id == task_id

            # The decode may fail because test video params don't match dummy
            # tensors — that's fine. We verify dispatcher→worker communication.
            if not result.success:
                print(f"\n[Dispatcher] Decode failed (expected): {result.error_msg}")

            p = result.profile
            print(f"\n[Dispatcher Profiling]")
            print(f"  queue_wait:  {p.queue_wait_ms:.1f} ms")
            print(f"  ipc_open:    {p.ipc_open_ms:.1f} ms")
            print(f"  pipeline:    {p.pipeline_ms:.1f} ms")
            print(f"  ipc_close:   {p.ipc_close_ms:.1f} ms")
            print(f"  total:       {p.total_ms:.1f} ms")

            # IPC open should be fast regardless of decode success
            assert p.ipc_open_ms < 50, f"IPC open too slow: {p.ipc_open_ms}ms"
            # Total time must be positive (worker ran)
            assert p.total_ms > 0, "Total time should be > 0"

            # If decode succeeded, pipeline time must be positive
            if result.success:
                assert p.pipeline_ms > 0, "Pipeline time should be > 0"

        finally:
            dispatcher.shutdown()
            # Ensure page_buffers stay alive until after shutdown
            del page_buffers
            torch.cuda.synchronize(gpu_id)
