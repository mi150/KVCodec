"""Decode worker process entry point.

Runs in a separate process spawned by DecodeDispatcher. Takes tasks from a
queue, opens CUDA IPC handles, runs GStreamer decode, and returns results.
"""

import os
import time
import tempfile
import multiprocessing as mp
from typing import Optional

import torch

from .data_types import DecodeTask, DecodeLLM265Task, DecodeResult, DecodeProfile
from .ipc_utils import tensor_from_ipc


def _process_llm265_task(
    task: 'DecodeLLM265Task',
    result_queue: mp.Queue,
    gpu_id: int,
    kv_cache_tensors_cache,
):
    """Process a single LLM265 NVDEC decode task."""
    import lmcache.c_ops as c_ops

    profile = DecodeProfile()
    t_start = time.perf_counter()
    profile.queue_wait_ms = (t_start - task.submit_time_ns / 1e9) * 1000

    temp_path = None
    output_buffer = None
    try:
        # Open IPC handles
        t0 = time.perf_counter()
        if kv_cache_tensors_cache is None:
            kv_cache_tensors_cache_local = [
                tensor_from_ipc(h, gpu_id)
                for h in task.kv_cache_ipc_handles
            ]
        else:
            kv_cache_tensors_cache_local = kv_cache_tensors_cache

        slot_mapping = tensor_from_ipc(task.slot_mapping_ipc_handle, gpu_id)
        profile.ipc_open_ms = (time.perf_counter() - t0) * 1000

        # Write temp mp4
        tmp_fd, temp_path = tempfile.mkstemp(suffix=".mp4")
        os.write(tmp_fd, task.video_bytes)
        os.close(tmp_fd)

        # Preallocate output buffer
        height = 2 * task.num_tokens
        width = task.num_heads * task.head_size
        output_buffer = torch.zeros(
            [task.num_layers_in_chunk, height, width, 3],
            dtype=torch.uint8, device=f'cuda:{gpu_id}')

        # NVDEC decode
        t0 = time.perf_counter()
        c_ops.decode_video_to_tensor_simple_cpp(temp_path, output_buffer, gpu_id)
        torch.cuda.synchronize(gpu_id)
        profile.pipeline_ms = (time.perf_counter() - t0) * 1000

        # Extract R channel
        frames_gray = output_buffer[:, :, :, 0]  # [nlc, 2*num_tokens, hidden_size]

        # Deserialize delta tensors
        delta_keys = torch.frombuffer(bytearray(task.delta_keys), dtype=torch.float32).to(f'cuda:{gpu_id}')
        delta_values = torch.frombuffer(bytearray(task.delta_values), dtype=torch.float32).to(f'cuda:{gpu_id}')

        # Per-layer dequantize + paged write
        for i in range(task.num_layers_in_chunk):
            layer_id = task.layer_start_idx + i
            if layer_id >= task.total_num_layers:
                break

            key_uint8 = frames_gray[i, :task.num_tokens, :]
            val_uint8 = frames_gray[i, task.num_tokens:, :]

            dk = delta_keys[i]
            dv = delta_values[i]

            key_fp = ((key_uint8.float() - 127.0) * dk).to(torch.float16)
            val_fp = ((val_uint8.float() - 127.0) * dv).to(torch.float16)

            key_fp = key_fp.reshape(task.num_tokens, task.num_heads, task.head_size)
            val_fp = val_fp.reshape(task.num_tokens, task.num_heads, task.head_size)

            layer_data = torch.stack([key_fp, val_fp], dim=0)  # [2, num_tokens, num_heads, head_size]

            kv_cache = kv_cache_tensors_cache_local[layer_id]
            valid_slots = slot_mapping[:task.num_tokens]
            valid_mask = valid_slots >= 0
            valid_slots_filtered = valid_slots[valid_mask]
            if valid_slots_filtered.numel() > 0:
                page_size = kv_cache.shape[2]
                page_indices = valid_slots_filtered // page_size
                page_offsets = valid_slots_filtered % page_size
                kv_cache[:, page_indices, page_offsets, :, :] = \
                    layer_data[:, valid_mask, :, :].to(kv_cache.dtype)

        del slot_mapping
        profile.total_ms = (time.perf_counter() - t_start) * 1000
        result_queue.put(
            DecodeResult(task_id=task.task_id, success=True, profile=profile)
        )

    except Exception as e:
        profile.total_ms = (time.perf_counter() - t_start) * 1000
        result_queue.put(
            DecodeResult(
                task_id=task.task_id,
                success=False,
                error_msg=str(e),
                profile=profile,
            )
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        if output_buffer is not None:
            del output_buffer


def _decode_worker_main(
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    gpu_id: int,
    worker_id: int,
):
    """Decode worker process main loop.

    Long-running entry point that pulls DecodeTask objects from task_queue,
    performs GStreamer video decode into paged KV-cache memory via CUDA IPC,
    and puts DecodeResult objects into result_queue.

    Send None to task_queue to shut down the worker.
    """
    torch.cuda.set_device(gpu_id)
    torch.zeros(1, device=f"cuda:{gpu_id}")  # init CUDA context

    import lmcache.c_ops as c_ops

    # Cache: open KV cache IPC handles once, reuse across tasks
    kv_cache_tensors_cache = None  # List[torch.Tensor] per layer
    kv_cache_pointers_cache = None  # int64 GPU tensor of child-local data_ptr()

    while True:
        task = task_queue.get()
        if task is None:  # sentinel: shutdown
            break

        if isinstance(task, DecodeLLM265Task):
            _process_llm265_task(task, result_queue, gpu_id, kv_cache_tensors_cache)
            if kv_cache_tensors_cache is None:
                kv_cache_tensors_cache = [
                    tensor_from_ipc(h, gpu_id)
                    for h in task.kv_cache_ipc_handles
                ]
            continue

        profile = DecodeProfile()
        t_start = time.perf_counter()
        profile.queue_wait_ms = (t_start - task.submit_time_ns / 1e9) * 1000

        try:
            # Open IPC handles to get GPU tensors
            t0 = time.perf_counter()

            # Rebuild kv_cache_pointers from per-layer IPC handles (cached)
            if kv_cache_tensors_cache is None:
                kv_cache_tensors_cache = [
                    tensor_from_ipc(h, gpu_id)
                    for h in task.kv_cache_ipc_handles
                ]
                num_layers = len(kv_cache_tensors_cache)
                ptrs_cpu = torch.tensor(
                    [t.data_ptr() for t in kv_cache_tensors_cache],
                    dtype=torch.int64,
                )
                kv_cache_pointers_cache = ptrs_cpu.to(f"cuda:{gpu_id}")

            kv_cache_pointers = kv_cache_pointers_cache
            slot_mapping = tensor_from_ipc(
                task.slot_mapping_ipc_handle, gpu_id
            )

            max_key_tensor = None
            if task.max_key_ipc_handle is not None:
                max_key_tensor = tensor_from_ipc(
                    task.max_key_ipc_handle, gpu_id
                )
            max_value_tensor = None
            if task.max_value_ipc_handle is not None:
                max_value_tensor = tensor_from_ipc(
                    task.max_value_ipc_handle, gpu_id
                )
            profile.ipc_open_ms = (time.perf_counter() - t0) * 1000

            # Write video bytes to a temp file for GStreamer
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
            try:
                os.write(tmp_fd, task.video_bytes)
                os.close(tmp_fd)

                reshape_params_tensor = None
                if task.reshape_params:
                    reshape_params_tensor = torch.tensor(
                        task.reshape_params, dtype=torch.int64
                    )

                # GStreamer decode into paged memory
                t0 = time.perf_counter()
                c_ops.decode_video_to_paged_memory_cpp(
                    tmp_path,
                    kv_cache_pointers,
                    slot_mapping,
                    task.st,
                    task.end,
                    task.seq_len,
                    gpu_id,
                    task.headnum,
                    task.headdim,
                    task.page_buffer_size,
                    max_key_tensor,
                    max_value_tensor,
                    reshape_params_tensor,
                )
                torch.cuda.synchronize(gpu_id)
                profile.pipeline_ms = (time.perf_counter() - t0) * 1000
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

            # Release per-task IPC tensor references (not the cached KV ones)
            t0 = time.perf_counter()
            del slot_mapping, max_key_tensor, max_value_tensor
            profile.ipc_close_ms = (time.perf_counter() - t0) * 1000

            profile.total_ms = (time.perf_counter() - t_start) * 1000
            result_queue.put(
                DecodeResult(task_id=task.task_id, success=True, profile=profile)
            )

        except Exception as e:
            profile.total_ms = (time.perf_counter() - t_start) * 1000
            result_queue.put(
                DecodeResult(
                    task_id=task.task_id,
                    success=False,
                    error_msg=str(e),
                    profile=profile,
                )
            )
