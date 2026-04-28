# KVCodec Baseline Encoders Design: ShadowServe & LLM265

Date: 2026-04-28

## Overview

在现有 KVCodecSerializer/Deserializer 内部新增两种编码 baseline，用于与 KVCodec 的 reshape + H.265 lossless 方案进行压缩率和性能对比。

- **ShadowServe**：复用 KVCodec 量化 + Deflate 压缩（无 reshape，无视频编码）
- **LLM265**：标准 RTN INT8 量化 + 灰度 H.265 编码（qp=0，layer 作为帧维度）

## 激活方式

通过环境变量在 `KVCodecSerializer.serialize()` 入口处路由：

```python
# 优先级：ABLATION_NO_COMPRESSION > BASELINE_SHADOWSERVE > BASELINE_LLM265 > 默认 KVCodec
if os.environ.get("ABLATION_NO_COMPRESSION", "0") == "1":
    return self._serialize_raw_fp16(tensor)
if os.environ.get("BASELINE_SHADOWSERVE", "0") == "1":
    return self._serialize_shadowserve(tensor)
if os.environ.get("BASELINE_LLM265", "0") == "1":
    return self._serialize_llm265(tensor)
```

Decoder 端同理，通过 magic number 自动识别格式，或在 cache_engine.py 的 retrieve 路径中根据环境变量选择反序列化逻辑。

## 输出格式

两个 baseline 都输出 `List[BytesBufferMemoryObj]`（每层一个），与现有 KVCodec 保持一致，存储层无需改动。

---

## ShadowServe Baseline

### 量化方法

完全复用 KVCodec 的分层量化逻辑（`self.quantize()`），per-layer bins 配置不变。

### Encoder 路径 (`_serialize_shadowserve`)

1. `tensor.cpu()` → 分离 key/value tensors
2. 调用 `self.quantize(key_tensors, value_tensors)` — 复用 KVCodec 分层量化
3. int8 → uint8 偏移（`+ bins//2 - 1`，和 KVCodec 一致）
4. 逐层：uint8 数据 `tobytes()` → `zlib.compress()` → compressed bytes
5. 每层打包为一个 `BytesBufferMemoryObj`

### 二进制格式（每层）

```
[Header]
- magic: 0xAB2A0001 (4 bytes, 标识 ShadowServe 格式)
- tensor_shape: 5 ints (20 bytes) — [2, num_layers, num_tokens, num_heads, head_size]
- layer_idx: 1 int (4 bytes)
- max_key_size: 4 bytes
- max_value_size: 4 bytes
- compressed_size: 4 bytes
[Data]
- max_key_bytes (float32)
- max_value_bytes (float32)
- compressed_data (zlib deflate)
```

### Decoder 路径

1. 通过 magic `0xAB2A0001` 识别 ShadowServe 格式
2. `zlib.decompress()` → uint8 bytes → 还原为 uint8 tensor
3. uint8 → int8（减去偏移）→ CPU 反量化为 FP16（`tensor * max_value / C`）
4. 复用 ABLATION_NO_COMPRESSION 的 raw FP16 写入 paged memory 路径

### 配置

- zlib 压缩级别默认 `zlib.Z_DEFAULT_COMPRESSION`（level 6）
- 可通过环境变量 `SHADOWSERVE_ZLIB_LEVEL` 调整（0-9）

---

## LLM265 Baseline

### 量化方法

使用标准 Round-to-Nearest (RTN) INT8 量化，不同于 KVCodec 的分层 bins 量化：

- `Δ = max(|w|) / 127`（每层一个全局 Δ）
- `quantized = Round(w / Δ)`，范围 `[-127, 127]`
- 偏移到 `[0, 254]`（`+ 127`），存为 uint8
- 每层保存一个 `Δ` 值（float32 标量）用于反量化

### Encoder 路径 (`_serialize_llm265`)

1. `tensor.cpu()` → tensor shape `[2, num_layers, num_tokens, hidden_size]`
2. RTN INT8 量化（per-layer 全局 Δ）
3. 只用 Y 通道（灰度）：每层数据 `[num_tokens, hidden_size]` → 灰度帧
   - key 和 value 上下拼接为一帧：`height = 2 * num_tokens, width = hidden_size`
4. Layer 作为帧维度：所有层的灰度帧组成视频序列（帧数 = num_layers）
5. H.265 编码（qp=0）：
   - 像素格式：`gray`（仅 Y 通道）
   - ffmpeg 参数：`-pix_fmt gray -c:v libx265 -x265-params qp=0:no-sao=1:no-deblock=1`
6. 按每 3 层分 chunk，每个 chunk 打包为一个 `BytesBufferMemoryObj`

### 二进制格式（每个 chunk）

```
[Header]
- magic: 0xAB3A0001 (4 bytes, 标识 LLM265 格式)
- tensor_shape: 5 ints (20 bytes)
- num_layers_in_chunk: 1 int (4 bytes)
- layer_start_idx: 1 int (4 bytes)
- delta_key_size: 4 bytes
- delta_value_size: 4 bytes
- video_size: 4 bytes
[Data]
- delta_key_bytes (float32, 每层一个 Δ)
- delta_value_bytes (float32, 每层一个 Δ)
- video_bytes (H.265 encoded)
```

### Decoder 路径

1. 通过 magic `0xAB3A0001` 识别 LLM265 格式
2. C++ NVDEC 解码 H.265 灰度视频 → 得到 uint8 tensor（不做反量化，不写 paged memory）
   - 复用现有 C++ 解码能力，但只取解码后的原始帧数据
   - 每帧是 key+value 上下拼接的灰度图（height=2*num_tokens, width=hidden_size）
3. 解码完成后统一执行反量化 + 写入 paged memory：
   - 按上下半帧分离 key/value：`key = frame[:num_tokens, :]`, `value = frame[num_tokens:, :]`
   - RTN 反量化：`fp16_val = (uint8_val.float() - 127) * Δ`，在 GPU 上执行
   - reshape 为 `[num_tokens, num_heads, head_size]` 后写入 paged memory

---

## 方案对比

| 维度 | KVCodec | ShadowServe | LLM265 |
|------|---------|-------------|--------|
| 量化 | 分层 bins（16/32） | 分层 bins（16/32，复用 KVCodec） | 统一 RTN INT8（256 bins） |
| Reshape | 复杂 head/height reshape | 无 | 无 |
| 压缩方式 | H.265 lossless (yuv444p) | Deflate (zlib) | H.265 qp=0 (gray) |
| 像素格式 | yuv444p（RGB 3通道） | N/A | gray（仅 Y 通道） |
| 帧结构 | 每 3 层 chunk，reshape 后 2D 帧 | N/A（逐层 zlib） | 每层一帧灰度图 |
| 解码依赖 | C++ NVDEC | Python zlib (CPU) | C++ NVDEC |

## 涉及文件

- `kvcodec_encoder.py`：新增 `_serialize_shadowserve()`, `_serialize_llm265()`, `_quantize_rtn_int8()`
- `kvcodec_decoder.py`：新增 ShadowServe 和 LLM265 的反序列化逻辑
- `cache_engine.py`：decoder 端环境变量路由（retrieve 路径）
