import time
from dataclasses import dataclass, field
from typing import Any, Optional, List


@dataclass
class DecodeTask:
    task_id: str
    video_bytes: bytes
    slot_mapping_ipc_handle: Any  # IpcHandle
    slot_mapping_size: int
    kv_cache_ipc_handles: List[Any]  # List[IpcHandle], one per KV cache layer
    st: int
    end: int
    seq_len: int
    gpu_id: int
    headnum: int
    headdim: int
    page_buffer_size: int
    max_key_ipc_handle: Optional[Any] = None  # IpcHandle or None
    max_key_size: int = 0
    max_value_ipc_handle: Optional[Any] = None  # IpcHandle or None
    max_value_size: int = 0
    reshape_params: Optional[List[int]] = None
    submit_time_ns: int = field(default_factory=time.perf_counter_ns)


@dataclass
class DecodeLLM265Task:
    task_id: str
    video_bytes: bytes
    kv_cache_ipc_handles: List[Any]  # List[IpcHandle], one per KV cache layer
    slot_mapping_ipc_handle: Any  # IpcHandle
    slot_mapping_size: int
    gpu_id: int
    num_layers_in_chunk: int
    layer_start_idx: int
    total_num_layers: int
    num_tokens: int
    num_heads: int
    head_size: int
    page_buffer_size: int
    delta_keys: bytes    # float32 tensor serialized as bytes
    delta_values: bytes  # float32 tensor serialized as bytes
    submit_time_ns: int = field(default_factory=time.perf_counter_ns)


@dataclass
class DecodeNvdecProfileTask:
    task_id: str
    video_bytes: bytes
    gpu_id: int
    submit_time_ns: int = field(default_factory=time.perf_counter_ns)


@dataclass
class DecodeProfile:
    queue_wait_ms: float = 0.0
    ipc_open_ms: float = 0.0
    pipeline_ms: float = 0.0
    ipc_close_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class DecodeResult:
    task_id: str
    success: bool
    error_msg: Optional[str] = None
    profile: DecodeProfile = field(default_factory=DecodeProfile)
