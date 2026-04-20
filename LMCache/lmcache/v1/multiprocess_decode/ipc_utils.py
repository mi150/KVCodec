"""CUDA IPC utility functions for cross-process tensor sharing.

Uses PyTorch's internal CUDA IPC mechanism (storage._share_cuda_ /
TypedStorage._new_shared_cuda) to share GPU memory between processes.
"""

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class IpcHandle:
    """Serializable container for all CUDA IPC metadata needed to
    reconstruct a tensor in another process."""

    device: int
    handle: bytes  # cudaIpcMemHandle (typically 64-66 bytes)
    storage_size_bytes: int
    storage_offset_bytes: int
    ref_counter_handle: bytes
    ref_counter_offset: int
    event_handle: bytes
    event_sync_required: bool
    # Tensor reconstruction metadata
    size: Tuple[int, ...]
    stride: Tuple[int, ...]
    storage_offset: int
    dtype: torch.dtype


def get_ipc_handle(tensor: torch.Tensor) -> IpcHandle:
    """Get a CUDA IPC handle for a tensor. The tensor must be on a CUDA device
    and contiguous.

    The returned IpcHandle contains all metadata needed to reconstruct the
    tensor in another process on the same machine.
    """
    assert tensor.is_cuda, "Tensor must be on a CUDA device"
    assert tensor.is_contiguous(), "Tensor must be contiguous"

    storage = tensor._typed_storage()
    (
        device,
        handle,
        storage_size_bytes,
        storage_offset_bytes,
        ref_counter_handle,
        ref_counter_offset,
        event_handle,
        event_sync_required,
    ) = storage._share_cuda_()

    return IpcHandle(
        device=device,
        handle=handle,
        storage_size_bytes=storage_size_bytes,
        storage_offset_bytes=storage_offset_bytes,
        ref_counter_handle=ref_counter_handle,
        ref_counter_offset=ref_counter_offset,
        event_handle=event_handle,
        event_sync_required=event_sync_required,
        size=tuple(tensor.size()),
        stride=tuple(tensor.stride()),
        storage_offset=tensor.storage_offset(),
        dtype=tensor.dtype,
    )


def open_ipc_handle(ipc_handle: IpcHandle, device: int = None) -> torch.Tensor:
    """Reconstruct a tensor from an IPC handle in the current (child) process.

    Args:
        ipc_handle: The IpcHandle obtained from get_ipc_handle() in the
            producer process.
        device: Target CUDA device index. If None, uses the device from
            the handle.

    Returns:
        A tensor sharing the same GPU memory as the original tensor in the
        producer process.
    """
    if device is None:
        device = ipc_handle.device

    torch.cuda._lazy_init()

    # Reconstruct storage via PyTorch's internal CUDA IPC mechanism
    storage = torch.UntypedStorage._new_shared_cuda(
        device,
        ipc_handle.handle,
        ipc_handle.storage_size_bytes,
        ipc_handle.storage_offset_bytes,
        ipc_handle.ref_counter_handle,
        ipc_handle.ref_counter_offset,
        ipc_handle.event_handle,
        ipc_handle.event_sync_required,
    )

    # Rebuild the tensor with original shape/stride/offset
    typed_storage = torch.storage.TypedStorage(
        wrap_storage=storage, dtype=ipc_handle.dtype, _internal=True
    )
    tensor = torch._utils._rebuild_tensor(
        typed_storage,
        ipc_handle.storage_offset,
        ipc_handle.size,
        ipc_handle.stride,
    )
    return tensor


def tensor_from_ipc(ipc_handle: IpcHandle, device: int = None) -> torch.Tensor:
    """Convenience alias for open_ipc_handle.

    Reconstructs a tensor from an IPC handle. This is the primary entry point
    for worker processes that need to access shared GPU memory.
    """
    return open_ipc_handle(ipc_handle, device)
