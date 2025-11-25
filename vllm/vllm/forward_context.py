# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata

logger = init_logger(__name__)

track_batchsize: bool = envs.VLLM_LOG_BATCHSIZE_INTERVAL >= 0
last_logging_time: float = 0
forward_start_time: float = 0
batchsize_logging_interval: float = envs.VLLM_LOG_BATCHSIZE_INTERVAL
batchsize_forward_time: defaultdict = defaultdict(list)


class BatchDescriptor(NamedTuple):
    """
    Batch descriptor for cudagraph dispatching. We should keep the num of
    items as minimal as possible to properly and uniquely describe the padded
    batch for cudagraph.
    """
    num_tokens: int
    uniform_decode: bool = False
    """
    False can also be used for an uniform decode batch to dispatch to the 
    cudagraph supporting non-uniform batches.
    """

    @property
    def non_uniform(self) -> "BatchDescriptor":
        """
        Return a non-uniform version of current batch descriptor.
        """
        return BatchDescriptor(self.num_tokens, uniform_decode=False)


def _compute_chunked_local_num_tokens(num_tokens_across_dp_cpu: list[int],
                                      max_num_tokens: int,
                                      chunk_idx: int) -> list[int]:
    dp_size = len(num_tokens_across_dp_cpu)

    local_size = [-1] * dp_size
    for i in range(dp_size):
        dp_tokens = num_tokens_across_dp_cpu[i]
        local_size[i] = min(max_num_tokens,
                            dp_tokens - (max_num_tokens * chunk_idx))
        if local_size[i] <= 0:
            local_size[i] = 1  # ensure lockstep even if done
    return local_size


@dataclass
class DPMetadata:
    max_tokens_across_dp_cpu: torch.Tensor
    cu_tokens_across_dp_cpu: torch.Tensor
    local_sizes: Optional[list[int]] = None

    @staticmethod
    def num_tokens_across_dp(num_tokens: int, dp_size: int,
                             dp_rank: int) -> torch.Tensor:
        """
        Gather the num_tokens across all DP ranks and return results in a
        CPU tensor of size dp_size.
        """
        num_tokens_across_dp = [0] * dp_size
        num_tokens_across_dp[dp_rank] = num_tokens
        num_tokens_tensor = torch.tensor(num_tokens_across_dp,
                                         device="cpu",
                                         dtype=torch.int32)
        from vllm.distributed.parallel_state import get_dp_group
        dist.all_reduce(num_tokens_tensor, group=get_dp_group().cpu_group)
        return num_tokens_tensor

    @staticmethod
    def make(
            parallel_config: ParallelConfig,
            attn_metadata: Any,
            num_tokens: int,
            num_tokens_across_dp: Optional[torch.Tensor] = None
    ) -> "DPMetadata":

        assert parallel_config.data_parallel_size > 1
        dp_size = parallel_config.data_parallel_size
        dp_rank = parallel_config.data_parallel_rank
        if attn_metadata is not None and hasattr(attn_metadata,
                                                 "num_prefill_tokens"):
            # for v0 attention backends
            batchsize = attn_metadata.num_prefill_tokens + \
                attn_metadata.num_decode_tokens
        else:
            # for v1 attention backends or no attn_metadata
            batchsize = num_tokens

        # If num_tokens_across_dp is None, it will be computed by all_reduce
        # Otherwise, num_tokens_across_dp[dp_rank] should be equal to batchsize
        assert (num_tokens_across_dp is None
                or num_tokens_across_dp[dp_rank] == batchsize)
        if num_tokens_across_dp is None:
            num_tokens_across_dp = DPMetadata.num_tokens_across_dp(
                batchsize, dp_size, dp_rank)
        max_tokens_across_dp_cpu = torch.max(num_tokens_across_dp)
        cu_tokens_across_dp_cpu = torch.cumsum(num_tokens_across_dp, dim=0)
        return DPMetadata(max_tokens_across_dp_cpu, cu_tokens_across_dp_cpu)

    @contextmanager
    def chunked_sizes(self, max_chunk_size_per_rank: int, chunk_idx: int):
        """
        Context manager to compute and temporarily set the per-rank local token
        sizes for a specific chunk during chunked forward execution.

        This is necessary to ensure each DP (data parallel) rank processes its
        designated portion of tokens in lockstep with others, even when the
        token counts are uneven or some ranks have completed their input early.

        For chunked execution, we break up the total tokens on each rank into
        multiple chunks (of at most `max_chunk_size_per_rank`), and for a given
        `chunk_idx`, this context manager sets `self.local_sizes` to the number
        of tokens to process in that chunk on each rank.

        It uses cumulative sizes (`cu_tokens_across_dp_cpu`) to derive the
        number of tokens per rank, and calls `_compute_chunked_local_num_tokens`
        to determine the chunk-wise split.

        `self.local_sizes` is only valid inside the context.

        Args:
            max_chunk_size_per_rank: The max number of tokens each rank is 
                                     allowed to process in this chunk.
            chunk_idx: The index of the chunk to compute sizes for.
        """
        cu_sizes = self.cu_tokens_across_dp_cpu
        num_tokens_across_dp_cpu = [
            (cu_sizes[i] -
             cu_sizes[i - 1]).item() if i > 0 else cu_sizes[0].item()
            for i in range(len(cu_sizes))
        ]
        self.local_sizes = _compute_chunked_local_num_tokens(
            num_tokens_across_dp_cpu, max_chunk_size_per_rank, chunk_idx)
        try:
            yield self.local_sizes
        finally:
            self.local_sizes = None

    def get_chunk_sizes_across_dp_rank(self) -> Optional[list[int]]:
        return self.local_sizes


class LayerDeserializeSignal:
    """管理每个request的每一层deserialize完成状态的信号器"""
    
    def __init__(self):
        # key: (req_id, layer_idx) -> threading.Event
        self._signals: dict[tuple[str, int], threading.Event] = {}
        self._lock = threading.Lock()
    
    def get_or_create_event(self, req_id: str, layer_idx: int) -> threading.Event:
        """获取或创建指定request和layer的Event对象"""
        key = (req_id, layer_idx)
        with self._lock:
            if key not in self._signals:
                self._signals[key] = threading.Event()
            return self._signals[key]
    
    def set_layer_ready(self, req_id: str, layer_idx: int):
        """标记某个request的某一层已经deserialize完成"""
        event = self.get_or_create_event(req_id, layer_idx)
        event.set()
    
    def wait_layer_ready(self, req_id: str, layer_idx: int, timeout: float = 60.0) -> bool:
        """等待某个request的某一层deserialize完成
        
        Args:
            req_id: 请求ID
            layer_idx: 层索引
            timeout: 超时时间（秒）
            
        Returns:
            True如果在超时前完成，False如果超时
        """
        event = self.get_or_create_event(req_id, layer_idx)
        return event.wait(timeout=timeout)
    
    def is_layer_ready(self, req_id: str, layer_idx: int) -> bool:
        """检查某个request的某一层是否已经deserialize完成"""
        event = self.get_or_create_event(req_id, layer_idx)
        return event.is_set()
    
    def clear_request(self, req_id: str):
        """清除某个request的所有信号"""
        with self._lock:
            keys_to_remove = [key for key in self._signals.keys() if key[0] == req_id]
            for key in keys_to_remove:
                del self._signals[key]


@dataclass
class ForwardContext:
    # copy from vllm_config.compilation_config.static_forward_context
    no_compile_layers: dict[str, Any]
    """
    Type AttentionMetadata for v0, 
    Type Dict[str, AttentionMetadata] for v1, map from layer_name of each 
    attention layer to its attention metadata
    set dynamically for each forward pass
    """
    attn_metadata: Union["AttentionMetadata", dict[str, "AttentionMetadata"]]
    # TODO: remove after making all virtual_engines share the same kv cache
    virtual_engine: int  # set dynamically for each forward pass
    # set dynamically for each forward pass
    dp_metadata: Optional[DPMetadata] = None
    # determine the cudagraph style at runtime to be FULL, PIECEWISE, or NONE.
    # by default NONE, no cudagraph is used.
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE
    batch_descriptor: Optional[BatchDescriptor] = None
    req_ids: Optional[list[str]] = None
    def __post_init__(self):
        assert self.cudagraph_runtime_mode in [
            CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL], \
            f"Invalid cudagraph runtime mode: {self.cudagraph_runtime_mode}"


_forward_context: Optional[ForwardContext] = None

# Global variables for layer-wise pipeline inference
# Managed separately from ForwardContext for better lifecycle control
_layer_deserialize_signal: Optional[LayerDeserializeSignal] = None
_current_request_id: Optional[str] = None


def get_forward_context() -> ForwardContext:
    """Get the current forward context."""
    assert _forward_context is not None, (
        "Forward context is not set. "
        "Please use `set_forward_context` to set the forward context.")
    return _forward_context


@contextmanager
def set_forward_context(
        attn_metadata: Any,
        vllm_config: VllmConfig,
        virtual_engine: int = 0,
        num_tokens: Optional[int] = None,
        num_tokens_across_dp: Optional[torch.Tensor] = None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        batch_descriptor: Optional[BatchDescriptor] = None,
        req_ids: Optional[list[str]] = None
        ):
    """A context manager that stores the current forward context,
    can be attention metadata, etc.
    Here we can inject common logic for every model forward pass.
    """
    global forward_start_time
    need_to_track_batchsize = track_batchsize and attn_metadata is not None
    if need_to_track_batchsize:
        forward_start_time = time.perf_counter()
    dp_metadata: Optional[DPMetadata] = None
    if vllm_config.parallel_config.data_parallel_size > 1 and (
            attn_metadata is not None or num_tokens is not None):
        dp_metadata = DPMetadata.make(vllm_config.parallel_config,
                                      attn_metadata, num_tokens or 0,
                                      num_tokens_across_dp)

    global _forward_context
    prev_context = _forward_context
    _forward_context = ForwardContext(
        no_compile_layers=vllm_config.compilation_config.
        static_forward_context,
        virtual_engine=virtual_engine,
        attn_metadata=attn_metadata,
        dp_metadata=dp_metadata,
        cudagraph_runtime_mode=cudagraph_runtime_mode,
        batch_descriptor=batch_descriptor,
        req_ids=req_ids,
    )

    try:
        yield
    finally:
        global last_logging_time, batchsize_logging_interval
        if need_to_track_batchsize:
            if hasattr(attn_metadata, "num_prefill_tokens"):
                # for v0 attention backends
                batchsize = attn_metadata.num_prefill_tokens + \
                    attn_metadata.num_decode_tokens
            else:
                # for v1 attention backends
                batchsize = num_tokens
            # we use synchronous scheduling right now,
            # adding a sync point here should not affect
            # scheduling of the next batch
            from vllm.platforms import current_platform
            synchronize = current_platform.synchronize
            if synchronize is not None:
                synchronize()
            now = time.perf_counter()
            # time measurement is in milliseconds
            batchsize_forward_time[batchsize].append(
                (now - forward_start_time) * 1000)
            if now - last_logging_time > batchsize_logging_interval:
                last_logging_time = now
                forward_stats = []
                for bs, times in batchsize_forward_time.items():
                    if len(times) <= 1:
                        # can be cudagraph / profiling run
                        continue
                    medium = torch.quantile(torch.tensor(times), q=0.5).item()
                    medium = round(medium, 2)
                    forward_stats.append((bs, len(times), medium))
                forward_stats.sort(key=lambda x: x[1], reverse=True)
                if forward_stats:
                    logger.info(("Batchsize forward time stats "
                                 "(batchsize, count, median_time(ms)): %s"),
                                forward_stats)

        _forward_context = prev_context

# Liang: 添加获取当前layer deserialize信号的接口
def get_signal_for_layer() -> Optional[LayerDeserializeSignal]:
    """Get the current layer deserialize signal for pipeline inference.
    
    Returns:
        The current LayerDeserializeSignal instance, or None if not set.
    """
    return _layer_deserialize_signal

# Liang: 添加设置当前layer deserialize信号的接口
def set_signal_for_layer(signal: Optional[LayerDeserializeSignal]) -> None:
    """Set the layer deserialize signal for pipeline inference.
    
    Args:
        signal: The LayerDeserializeSignal instance to set, or None to clear.
    """
    global _layer_deserialize_signal
    _layer_deserialize_signal = signal

# Liang: 添加获取当前request id的接口
def get_request_id() -> Optional[str]:
    """Get the current request ID for pipeline inference.
    
    Returns:
        The current request ID, or None if not set.
    """
    return _current_request_id

# Liang: 添加设置当前request id的接口
def set_request_id(request_id: Optional[str]) -> None:
    """Set the request ID for pipeline inference.
    
    Args:
        request_id: The request ID to set, or None to clear.
    """
    global _current_request_id
    _current_request_id = request_id

# Liang: 添加检查当前batch是否需要等待layer deserialize的接口
def should_wait_for_deserialize(batch_request_ids: Optional[list[str]] = None) -> bool:
    """Check if the current forward pass should wait for layer deserialization.
    
    This function determines whether the current batch contains the request
    that is currently being deserialized, and thus needs to wait.
    
    Note: During torch.compile, this function returns False (no wait) to avoid
    compilation errors. The actual waiting logic only executes at runtime.
    
    Args:
        batch_request_ids: List of request IDs in the current batch.
                          If None, will try to extract from forward_context.
                          If extraction fails, will assume waiting is needed
                          (conservative approach for single-request batches).
    
    Returns:
        True if should wait for deserialization, False otherwise.
    """
    # During compilation, return False (no wait) to avoid compilation errors
    if torch.compiler.is_compiling():
        return False
    # Get the request ID that is currently being deserialized
    deserialize_req_id = get_request_id()
    
    # If no request is being deserialized, no need to wait
    if deserialize_req_id is None:
        # logger.info(f"[PIPELINE] No request ID, no need to wait")
        return False
    
    # If signal is not set, no need to wait
    if get_signal_for_layer() is None:
        # logger.info(f"[PIPELINE] No signal for layer, no need to wait")
        return False
    
    # If batch_request_ids is not provided, try to extract from forward_context
    if batch_request_ids is None:
        try:
            forward_ctx = get_forward_context()
            # Try to extract request IDs from attn_metadata
            # This is a best-effort approach and may not work for all vLLM versions
            attn_metadata = forward_ctx.attn_metadata
            
            # For v1 attention backends, attn_metadata might be a dict
            if isinstance(attn_metadata, dict):
                # Try to get request_ids from any of the attention metadata
                for metadata in attn_metadata.values():
                    if hasattr(metadata, 'request_ids'):
                        batch_request_ids = metadata.request_ids
                        # logger.info(f"[PIPELINE] Extracted batch request IDs: {batch_request_ids}")
                        break
            # For v0 attention backends, attn_metadata is a single object
            elif hasattr(attn_metadata, 'request_ids'):
                batch_request_ids = attn_metadata.request_ids
            
            # If we still can't extract, fall back to conservative behavior
            if batch_request_ids is None:
                # logger.info(
                #     "[PIPELINE] Cannot extract batch request IDs, "
                #     "assuming single-request batch needs to wait"
                # )
                return True
                
        except Exception as e:
            logger.info(
                f"[PIPELINE] Failed to extract batch request IDs: {e}, "
                "assuming single-request batch needs to wait"
            )
            return True
    
    # Check if the deserialize request is in the current batch
    if isinstance(batch_request_ids, (list, tuple)):
        return deserialize_req_id in batch_request_ids
    
    # If batch_request_ids is a single string, compare directly
    if isinstance(batch_request_ids, str):
        return deserialize_req_id == batch_request_ids
    
    # Conservative fallback: if we can't determine, assume we need to wait
    return True