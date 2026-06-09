"""DecodeDispatcher: manages a pool of decode worker processes.

Converts tensors to CUDA IPC handles, enqueues DecodeTask objects, and
collects DecodeResult objects from workers.
"""

import time
import uuid
import multiprocessing as mp
from multiprocessing import process as mp_process
from typing import Optional, List, Union

import torch

from .data_types import (
    DecodeTask,
    DecodeLLM265Task,
    DecodeNvdecProfileTask,
    DecodeResult,
)
from .ipc_utils import get_ipc_handle
from .worker import _decode_worker_main


class DecodeDispatcher:
    def __init__(self, num_workers: int, gpu_id: int, queue_maxsize: int = 64):
        self.gpu_id = gpu_id
        self.num_workers = num_workers
        self._kv_cache_ipc_handles = None

        ctx = mp.get_context("spawn")
        self.task_queue: mp.Queue = ctx.Queue(maxsize=queue_maxsize)
        self.result_queue: mp.Queue = ctx.Queue()
        self.workers: List[mp.Process] = []

        # Temporarily clear daemon flag on current process so we can spawn
        # children from vLLM's daemon TP workers.
        cur = mp_process.current_process()
        old_daemon = cur._config.get('daemon', False)
        cur._config['daemon'] = False
        try:
            for i in range(num_workers):
                p = ctx.Process(
                    target=_decode_worker_main,
                    args=(self.task_queue, self.result_queue, gpu_id, i),
                    daemon=False,
                    name=f"decode-worker-{i}",
                )
                p.start()
                self.workers.append(p)
        finally:
            cur._config['daemon'] = old_daemon

    def _get_kv_cache_ipc_handles(self, kv_caches: List[torch.Tensor]):
        """Create and cache per-layer IPC handles for KV cache tensors.

        The KV cache pool is allocated once and never moves, so we only
        need to create IPC handles on the first call.
        """
        if self._kv_cache_ipc_handles is None:
            self._kv_cache_ipc_handles = [
                get_ipc_handle(t) for t in kv_caches
            ]
        return self._kv_cache_ipc_handles

    def submit_task(
        self,
        video_bytes: bytes,
        kv_caches: List[torch.Tensor],
        slot_mapping: torch.Tensor,
        st: int, end: int,
        seq_len: int,
        headnum: int, headdim: int,
        page_buffer_size: int,
        max_key_tensor: Optional[torch.Tensor] = None,
        max_value_tensor: Optional[torch.Tensor] = None,
        reshape_params: Optional[Union[List[int], dict]] = None,
    ) -> str:
        """Submit a decode task. Converts tensors to IPC handles and enqueues.

        reshape_params accepts List[int] (Phase 0 style) or dict from
        _deserialize_videos_with_metadata — dicts are converted to list here.
        """
        task_id = uuid.uuid4().hex[:12]

        reshape_params_list = None
        if reshape_params is not None:
            if isinstance(reshape_params, dict):
                reshape_params_list = [
                    reshape_params['original_length'],
                    reshape_params['head_num'],
                    reshape_params['head_repeat_times'],
                    reshape_params['height_repeat_times'],
                    reshape_params['chunk_length'],
                    reshape_params['target_group_dim'],
                    reshape_params['repeat_times'],
                    reshape_params['chunk_length_per_repeat'],
                ]
            else:
                reshape_params_list = list(reshape_params)

        kv_ipc_handles = self._get_kv_cache_ipc_handles(kv_caches)

        task = DecodeTask(
            task_id=task_id,
            video_bytes=video_bytes,
            slot_mapping_ipc_handle=get_ipc_handle(slot_mapping),
            slot_mapping_size=slot_mapping.numel(),
            kv_cache_ipc_handles=kv_ipc_handles,
            st=st, end=end,
            seq_len=seq_len,
            gpu_id=self.gpu_id,
            headnum=headnum, headdim=headdim,
            page_buffer_size=page_buffer_size,
            max_key_ipc_handle=get_ipc_handle(max_key_tensor) if max_key_tensor is not None else None,
            max_key_size=max_key_tensor.numel() if max_key_tensor is not None else 0,
            max_value_ipc_handle=get_ipc_handle(max_value_tensor) if max_value_tensor is not None else None,
            max_value_size=max_value_tensor.numel() if max_value_tensor is not None else 0,
            reshape_params=reshape_params_list,
        )
        self.task_queue.put(task)
        return task_id

    def submit_llm265_task(
        self,
        video_bytes: bytes,
        kv_caches: List[torch.Tensor],
        slot_mapping: torch.Tensor,
        num_layers_in_chunk: int,
        layer_start_idx: int,
        total_num_layers: int,
        num_tokens: int,
        num_heads: int,
        head_size: int,
        page_buffer_size: int,
        delta_keys: torch.Tensor,
        delta_values: torch.Tensor,
    ) -> str:
        """Submit an LLM265 decode task."""
        task_id = uuid.uuid4().hex[:12]
        kv_ipc_handles = self._get_kv_cache_ipc_handles(kv_caches)

        task = DecodeLLM265Task(
            task_id=task_id,
            video_bytes=video_bytes,
            kv_cache_ipc_handles=kv_ipc_handles,
            slot_mapping_ipc_handle=get_ipc_handle(slot_mapping),
            slot_mapping_size=slot_mapping.numel(),
            gpu_id=self.gpu_id,
            num_layers_in_chunk=num_layers_in_chunk,
            layer_start_idx=layer_start_idx,
            total_num_layers=total_num_layers,
            num_tokens=num_tokens,
            num_heads=num_heads,
            head_size=head_size,
            page_buffer_size=page_buffer_size,
            delta_keys=delta_keys.cpu().numpy().tobytes(),
            delta_values=delta_values.cpu().numpy().tobytes(),
        )
        self.task_queue.put(task)
        return task_id

    def submit_nvdec_profile_task(self, video_bytes: bytes) -> str:
        """Submit a task that profiles only GStreamer/NVDEC decode."""
        task_id = uuid.uuid4().hex[:12]
        task = DecodeNvdecProfileTask(
            task_id=task_id,
            video_bytes=video_bytes,
            gpu_id=self.gpu_id,
        )
        self.task_queue.put(task)
        return task_id

    def collect_result(self, timeout: float = None) -> Optional[DecodeResult]:
        """Collect a completed result. Returns None on timeout."""
        try:
            return self.result_queue.get(timeout=timeout)
        except Exception:
            return None

    def collect_results(self, count: int, timeout: float = 30.0) -> List[DecodeResult]:
        """Collect multiple results within a shared timeout budget."""
        results = []
        deadline = time.perf_counter() + timeout
        for _ in range(count):
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            result = self.collect_result(timeout=remaining)
            if result is not None:
                results.append(result)
        return results

    def shutdown(self):
        """Send shutdown sentinels and wait for workers to exit."""
        for _ in self.workers:
            self.task_queue.put(None)
        for p in self.workers:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.workers.clear()
