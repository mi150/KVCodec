# Multi-Process GStreamer Decode Isolation Design

**Date:** 2026-04-20
**Status:** Approved
**Problem:** GStreamer decode 的同步阻塞特性导致 vLLM 推理延迟升高，即使有 CUDA stream 隔离也无法解决进程内的算法级阻塞。

## 背景

当前架构中，`decode_video_to_paged_memory_cpp()` 在 vLLM 进程内的线程池中执行。问题：

1. `g_main_loop_run()` 是同步阻塞调用
2. GStreamer 预编译插件内部的 CUDA context/stream 行为不可控
3. 线程池 worker 数量有限（默认5），并发 decode 任务会排队
4. 即使 CUDA stream 隔离已实现，进程内共享 CUDA context 仍可能产生隐式同步

**解决方案：** 将 decode 放到独立进程，彻底隔离 GStreamer 的 CUDA context 和 main loop。

## 架构总览

```
vLLM Process (主进程)                    Decode Worker Pool (独立进程)
┌─────────────────────────┐              ┌──────────────────────────┐
│  cache_engine.py        │              │  decode_worker.py (×N)   │
│  ┌───────────────────┐  │  task_queue  │  ┌────────────────────┐  │
│  │ DecodeDispatcher   │──┼─────────────┼─▶│ GStreamer Pipeline  │  │
│  │                    │  │  (mp.Queue)  │  │ g_main_loop_run()  │  │
│  │ - submit_task()    │  │              │  │                    │  │
│  │ - collect_result() │◀─┼─────────────┼──│ CUDA IPC write     │  │
│  └───────────────────┘  │ result_queue │  │ → vLLM paged mem   │  │
│                         │  (mp.Queue)  │  └────────────────────┘  │
│  vLLM paged GPU memory  │              │  独立 CUDA context       │
│  (通过 IPC handle 暴露)  │              │  独立 GStreamer main loop │
└─────────────────────────┘              └──────────────────────────┘
```

## 核心设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 数据传输 | CUDA IPC 直写 vLLM paged memory | 零拷贝，延迟最低，与现有 sparse_frame_kv_transfer 兼容 |
| 进程模型 | 长驻 worker 进程池 | 避免 GStreamer pipeline 初始化 + CUDA context 创建的重复开销 |
| 控制通道 | multiprocessing.Queue | 与现有代码风格一致，天然支持多 worker 消费 |
| Video 数据传递 | 直接通过 Queue 传 bytes | 压缩后数据量小，不值得引入 shm 管理复杂度 |

## 数据流

### 提交任务 (vLLM → Worker)

```python
@dataclass
class DecodeTask:
    task_id: str
    video_bytes: bytes
    ipc_handle: bytes          # cudaIpcGetMemHandle() 的结果, 64 bytes
    slot_mapping: List[int]    # 目标 page slot 信息
    layer_idx: int
    chunk_idx: int
    metadata: dict             # codec params, shape info 等
    submit_time_ns: int        # profiling: 提交时间戳
```

### 任务执行 (Worker 内部)

1. `cudaIpcOpenMemHandle()` → 获得目标 GPU 内存指针
2. 构建 GStreamer pipeline，运行 `g_main_loop_run()`
3. `on_frame_probed` 回调中，`sparse_frame_kv_transfer()` 直接写入目标地址
4. `cudaStreamSynchronize()` 确保写入完成
5. `cudaIpcCloseMemHandle()`
6. 通过 result_queue 回传结果

### 结果回传 (Worker → vLLM)

```python
@dataclass
class DecodeResult:
    task_id: str
    success: bool
    error_msg: Optional[str]
    profile: DecodeProfile
```

## Profiling 支持

```python
@dataclass
class DecodeProfile:
    queue_wait_ms: float    # 任务在 queue 中等待的时间
    ipc_open_ms: float      # cudaIpcOpenMemHandle 耗时
    pipeline_ms: float      # GStreamer pipeline 总耗时
    transfer_ms: float      # sparse_frame_kv_transfer 累计耗时
    ipc_close_ms: float     # cudaIpcCloseMemHandle 耗时
    total_ms: float         # 端到端总耗时
```

Dispatcher 侧聚合统计，支持按需打印或导出。

## 实现分阶段

### Phase 0: 轻量验证

独立脚本验证核心假设：

- **进程 A (模拟 vLLM 推理):** 分配 GPU tensor，持续 matmul 循环，记录延迟
- **进程 B (模拟 decode worker):** 通过 IPC handle 打开目标内存，调用 decode 写入

**通过标准：**
- 推理侧 matmul 延迟抖动 < 5%
- CUDA IPC 写入数据正确（checksum 验证）
- Profiling 各阶段时间合理（ipc_open < 1ms）

### Phase 1: 全量集成

| 组件 | 改动 |
|------|------|
| `decode_worker.py` (新) | Worker 进程主循环 |
| `decode_dispatcher.py` (新) | 管理 worker 进程池，提交任务，收集结果 |
| `cache_engine.py` | `_process_single_chunk` 改为通过 dispatcher 提交 |
| `gst_decode.cpp` | 新增接受外部 IPC 指针的入口 |

**不变的部分：**
- `vllm_v1_adapter.py` 接口不变
- `deserialize_signal` 机制不变
- GStreamer pipeline 逻辑不变（只是运行在不同进程）
- `kvcodec_decoder.py` 保持不变（worker 进程内部复用）

## DecodeDispatcher 接口

```python
class DecodeDispatcher:
    def __init__(self, num_workers: int, gpu_id: int):
        """启动 worker 进程池"""

    def submit_task(self, video_bytes: bytes, target_ptr: int,
                    slot_mapping: List[int], **kwargs) -> str:
        """提交 decode 任务，返回 task_id"""

    def collect_result(self, timeout: float = None) -> Optional[DecodeResult]:
        """非阻塞收集已完成的结果"""

    def shutdown(self):
        """优雅关闭所有 worker"""
```

## Worker 进程生命周期

```
spawn → CUDA context init → 等待任务 → [执行 decode 循环] → 收到 shutdown → 退出
```

- Worker 启动时初始化 CUDA context（`torch.cuda.set_device(gpu_id)`）
- 主循环从 task_queue 取任务，执行 decode，回传结果
- 收到 sentinel（None）时优雅退出
- 异常处理：decode 失败时回传 error result，worker 不退出

## 风险与缓解

| 风险 | 缓解 |
|------|------|
| CUDA IPC handle 在某些驱动版本下不稳定 | Phase 0 验证覆盖 |
| Worker 进程崩溃 | Dispatcher 监控进程状态，自动重启 |
| Queue 积压导致内存增长 | 设置 queue maxsize，dispatcher 侧背压控制 |
| IPC handle 泄漏 | Worker 内 try/finally 确保 close |
