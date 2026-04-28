"""Integration test for LLM265 NVDEC decode path.

Tests the full encode → NVDEC decode → dequantize round-trip:
1. Encoder: RTN INT8 quantize → RGB24 H.265 encode
2. Decoder: NVDEC decode → R channel extract → dequantize

Requires: GPU with NVDEC, GStreamer, ffmpeg with libx265.
"""
import os
import tempfile
import pytest
import torch
import numpy as np


def _has_nvdec():
    try:
        import lmcache.c_ops as c_ops
        return hasattr(c_ops, 'decode_video_to_tensor_simple_cpp')
    except ImportError:
        return False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not _has_nvdec(), reason="NVDEC C++ extension not available")
class TestLLM265NvdecRoundTrip:
    """Test LLM265 encode → NVDEC decode round-trip."""

    def test_rgb_encode_nvdec_decode_roundtrip(self):
        """Verify R-channel data survives RGB24 encode → NVDEC decode."""
        import lmcache.c_ops as c_ops
        import subprocess

        num_frames = 3
        height = 64
        width = 128

        torch.manual_seed(42)
        frames = torch.randint(0, 255, (num_frames, height, width), dtype=torch.uint8)

        rgb_frames = torch.zeros(num_frames, height, width, 3, dtype=torch.uint8)
        rgb_frames[:, :, :, 0] = frames
        frames_np = rgb_frames.cpu().numpy()
        all_bytes = b''.join([f.tobytes() for f in frames_np])

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            output_path = f.name

        try:
            process = subprocess.Popen(
                [
                    'ffmpeg', '-y',
                    '-f', 'rawvideo', '-vcodec', 'rawvideo',
                    '-pix_fmt', 'rgb24',
                    '-s', f'{width}x{height}',
                    '-r', '32',
                    '-i', 'pipe:0',
                    '-an',
                    '-c:v', 'libx265',
                    '-x265-params', 'qp=0:no-sao=1:no-deblock=1:wpp=1',
                    output_path,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout_data, stderr_data = process.communicate(input=all_bytes)
            assert process.returncode == 0, f"ffmpeg failed: {stderr_data.decode()}"

            gpu_id = 0
            output_buffer = torch.zeros(
                [num_frames, height, width, 3],
                dtype=torch.uint8, device=f'cuda:{gpu_id}')

            c_ops.decode_video_to_tensor_simple_cpp(output_path, output_buffer, gpu_id)
            torch.cuda.synchronize(gpu_id)

            decoded_r = output_buffer[:, :, :, 0].cpu()

            assert torch.equal(frames, decoded_r), \
                f"R channel mismatch: max diff = {(frames.int() - decoded_r.int()).abs().max().item()}"

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_full_quantize_dequantize_roundtrip(self):
        """Test RTN INT8 quantize → encode → NVDEC decode → dequantize."""
        import lmcache.c_ops as c_ops
        import subprocess

        num_tokens = 32
        num_heads = 8
        head_size = 128
        hidden_size = num_heads * head_size
        height = 2 * num_tokens

        torch.manual_seed(123)
        key_data = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
        val_data = torch.randn(num_tokens, hidden_size, dtype=torch.float16)

        def quantize(t):
            max_abs = torch.amax(torch.abs(t)).item()
            if max_abs == 0:
                return torch.zeros_like(t, dtype=torch.uint8), 0.0
            delta = max_abs / 127.0
            q = torch.round(t.float() / delta).clamp(-127, 127).to(torch.int16)
            return (q + 127).to(torch.uint8), delta

        key_uint8, dk = quantize(key_data)
        val_uint8, dv = quantize(val_data)

        frame = torch.cat([key_uint8, val_uint8], dim=0)
        frames = frame.unsqueeze(0)

        rgb_frames = torch.zeros(1, height, hidden_size, 3, dtype=torch.uint8)
        rgb_frames[:, :, :, 0] = frames

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            output_path = f.name

        try:
            frames_np = rgb_frames.cpu().numpy()
            all_bytes = b''.join([f.tobytes() for f in frames_np])

            process = subprocess.Popen(
                [
                    'ffmpeg', '-y',
                    '-f', 'rawvideo', '-vcodec', 'rawvideo',
                    '-pix_fmt', 'rgb24',
                    '-s', f'{hidden_size}x{height}',
                    '-r', '32',
                    '-i', 'pipe:0',
                    '-an',
                    '-c:v', 'libx265',
                    '-x265-params', 'qp=0:no-sao=1:no-deblock=1:wpp=1',
                    output_path,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout_data, stderr_data = process.communicate(input=all_bytes)
            assert process.returncode == 0, f"ffmpeg failed: {stderr_data.decode()}"

            gpu_id = 0
            output_buffer = torch.zeros(
                [1, height, hidden_size, 3],
                dtype=torch.uint8, device=f'cuda:{gpu_id}')

            c_ops.decode_video_to_tensor_simple_cpp(output_path, output_buffer, gpu_id)
            torch.cuda.synchronize(gpu_id)

            decoded_gray = output_buffer[0, :, :, 0]

            dec_key = decoded_gray[:num_tokens, :]
            dec_val = decoded_gray[num_tokens:, :]

            key_fp = ((dec_key.float() - 127.0) * dk).to(torch.float16)
            val_fp = ((dec_val.float() - 127.0) * dv).to(torch.float16)

            key_orig_gpu = key_data.to(f'cuda:{gpu_id}')
            val_orig_gpu = val_data.to(f'cuda:{gpu_id}')

            key_err = (key_fp - key_orig_gpu).abs().max().item()
            val_err = (val_fp - val_orig_gpu).abs().max().item()

            assert key_err < 0.05, f"Key dequant error too large: {key_err}"
            assert val_err < 0.05, f"Val dequant error too large: {val_err}"

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)
