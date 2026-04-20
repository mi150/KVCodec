import os
import pickle
import time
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
