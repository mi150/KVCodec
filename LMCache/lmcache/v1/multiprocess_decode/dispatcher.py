"""DecodeDispatcher: manages a pool of decode worker processes.

Converts tensors to CUDA IPC handles, enqueues DecodeTask objects, and
collects DecodeResult objects from workers.
"""

import uuid
import multiprocessing as mp
from typing import Optional, List

import torch

from .data_types import DecodeTask, DecodeResult
from .ipc_utils import get_ipc_handle
from .worker import _decode_worker_main


class DecodeDispatcher:
    def __init__(self, num_workers: int, gpu_id: int, queue_maxsize: int = 64):
        self.gpu_id = gpu_id
        self.num_workers = num_workers

        ctx = mp.get_context("spawn")
        self.task_queue: mp.Queue = ctx.Queue(maxsize=queue_maxsize)
        self.result_queue: mp.Queue = ctx.Queue()
        self.workers: List[mp.Process] = []
        for i in range(num_workers):
            p = ctx.Process(
                target=_decode_worker_main,
                args=(self.task_queue, self.result_queue, gpu_id, i),
                daemon=True,
                name=f"decode-worker-{i}",
            )
            p.start()
            self.workers.append(p)

    def submit_task(
        self,
        video_bytes: bytes,
        kv_cache_pointers: torch.Tensor,
        slot_mapping: torch.Tensor,
        st: int, end: int,
        seq_len: int,
        headnum: int, headdim: int,
        page_buffer_size: int,
        max_key_tensor: Optional[torch.Tensor] = None,
        max_value_tensor: Optional[torch.Tensor] = None,
        reshape_params: Optional[List[int]] = None,
    ) -> str:
        """Submit a decode task. Converts tensors to IPC handles and enqueues."""
        task_id = uuid.uuid4().hex[:12]

        task = DecodeTask(
            task_id=task_id,
            video_bytes=video_bytes,
            ipc_handle=b"",  # reserved field
            slot_mapping_ipc_handle=get_ipc_handle(slot_mapping),
            slot_mapping_size=slot_mapping.numel(),
            kv_cache_pointers_ipc_handle=get_ipc_handle(kv_cache_pointers),
            kv_cache_pointers_size=kv_cache_pointers.numel(),
            st=st, end=end,
            seq_len=seq_len,
            gpu_id=self.gpu_id,
            headnum=headnum, headdim=headdim,
            page_buffer_size=page_buffer_size,
            max_key_ipc_handle=get_ipc_handle(max_key_tensor) if max_key_tensor is not None else None,
            max_key_size=max_key_tensor.numel() if max_key_tensor is not None else 0,
            max_value_ipc_handle=get_ipc_handle(max_value_tensor) if max_value_tensor is not None else None,
            max_value_size=max_value_tensor.numel() if max_value_tensor is not None else 0,
            reshape_params=reshape_params,
        )
        self.task_queue.put(task)
        return task_id

    def collect_result(self, timeout: float = None) -> Optional[DecodeResult]:
        """Collect a completed result. Returns None on timeout."""
        try:
            return self.result_queue.get(timeout=timeout)
        except Exception:
            return None

    def shutdown(self):
        """Send shutdown sentinels and wait for workers to exit."""
        for _ in self.workers:
            self.task_queue.put(None)
        for p in self.workers:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.workers.clear()
