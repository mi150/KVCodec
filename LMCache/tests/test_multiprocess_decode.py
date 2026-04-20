import pickle
import time
import pytest
from lmcache.v1.multiprocess_decode.data_types import (
    DecodeTask, DecodeResult, DecodeProfile,
)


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
