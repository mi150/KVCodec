# KVCodec Reproduction Guide

This repository contains a modified vLLM tree and a modified LMCache tree for
remote KV-cache storage and retrieval with either `kvcodec` or `cachegen`
serialization.

## 1. Prepare the Docker Environment

Install Docker and the NVIDIA Container Toolkit on the host machine, then pull
the DeepStream base image:

```bash
docker pull nvcr.io/nvidia/deepstream:9.1-triton-multiarch
```

Clone this repository under the host directory that will be mounted into the
container:

```bash
git clone https://github.com/mi150/KVCodec.git
cd KVCodec
```

Start the container with GPU access, host networking, large shared memory, and
the workspace mount:

```bash
docker run -it \
  --cap-add=NET_ADMIN \
  --runtime=nvidia \
  --ipc=host \
  --net=host \
  --shm-size=512G \
  --gpus all \
  -v "$PWD:/workspace/KVCodec" \
  -w /workspace/KVCodec \
  nvcr.io/nvidia/deepstream:9.1-triton-multiarch
```

All remaining commands use the anonymized `/workspace/KVCodec` path and are
expected to run inside the container.

## 2. Install vLLM

Install the local vLLM source tree first:

```bash
cd /workspace/KVCodec/vllm
pip install -U pip
pip install -e . --no-build-isolation
```

Verify that the local CLI is available:

```bash
vllm --help
```

## 3. Install LMCache

Install the local LMCache source tree after vLLM:

```bash
cd /workspace/KVCodec/LMCache
export DEEPSTREAM_HOME=/opt/nvidia/deepstream/deepstream-9.1
export DEEPSTREAM_INC=${DEEPSTREAM_HOME}/sources/includes
export DEEPSTREAM_LIB=${DEEPSTREAM_HOME}/lib
export LD_LIBRARY_PATH=${DEEPSTREAM_LIB}:${LD_LIBRARY_PATH}
pip install -e . --no-build-isolation
```

Verify that the LMCache server entrypoint is available:

```bash
which lmcache_server
```

If runtime loading fails because a local file still refers to a
`deepstream-7.1` path, either update that path to `deepstream-9.1` or create a
compatibility symlink inside the container.

## 4. Configure the Remote KV Backend

The example configuration is in:

```text
LMCache/examples/cachegen/example.yaml
```

The default configuration uses the LMCache TCP server on port `65434` and
selects the `kvcodec` serializer:

```yaml
chunk_size: 20000
local_cpu: False
remote_url: "lm://localhost:65434"
remote_serde: "kvcodec"
```

To use CacheGen instead, change only `remote_serde`:

```yaml
remote_serde: "cachegen"
```

Use the same `remote_serde` value for both the KV-cache writing run and the
consumer run.

## 5. Start the LMCache Server

Open one shell inside the container and start the LMCache server:

```bash
cd /workspace/KVCodec
lmcache_server localhost 65434 cpu
```

Keep this process running while starting and restarting vLLM. The first vLLM
run stores KV cache into this server, and the second vLLM run retrieves it.

## 6. Store KV Cache with `kv_both`

Open a second shell inside the same container and start vLLM in `kv_both` mode.
This mode both stores and retrieves KV cache.

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen
export LMCACHE_CONFIG_FILE=example.yaml
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0,1

vllm serve LargeWorldModel/LWM-Text-Chat-1M \
  --port 8071 \
  --gpu-memory-utilization 0.8 \
  --tensor-parallel-size 2 \
  --trust-remote-code \
  --max-model-len 200000 \
  --max-num-batched-tokens 20000 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
```

In a third shell, issue a request or run the benchmark so that vLLM computes and
stores the KV cache:

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen
bash bench_ttft.sh
```

After the benchmark finishes, stop only the vLLM server. Leave the LMCache
server running so the stored KV cache remains available.

## 7. Restart vLLM as a Consumer

Restart vLLM with the same model, LMCache config, tensor parallel size, and
backend, but change `kv_role` to `kv_consumer`. In this mode vLLM retrieves KV
cache from the LMCache server and does not store new KV cache.

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen
export LMCACHE_CONFIG_FILE=example.yaml
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0,1

vllm serve LargeWorldModel/LWM-Text-Chat-1M \
  --port 8071 \
  --gpu-memory-utilization 0.8 \
  --tensor-parallel-size 2 \
  --trust-remote-code \
  --max-model-len 200000 \
  --max-num-batched-tokens 20000 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer"}'
```

Run the same benchmark or replay the same requests:

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen
bash bench_ttft.sh
```

The consumer run should load previously stored KV cache from the LMCache server.

## 8. Switching Between `kvcodec` and `cachegen`

The backend is selected by `remote_serde` in the LMCache YAML file:

- `remote_serde: "kvcodec"` uses the KVCodec path.
- `remote_serde: "cachegen"` uses the CacheGen path.

When switching backends, restart both vLLM runs and use a clean LMCache server
state. The stored bytes are backend-specific, so a cache produced with
`kvcodec` should be consumed with `kvcodec`, and a cache produced with
`cachegen` should be consumed with `cachegen`.

Example:

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen
sed -i 's/remote_serde: "kvcodec"/remote_serde: "cachegen"/' example.yaml
```

Then repeat:

1. Start `lmcache_server localhost 65434 cpu`.
2. Start vLLM with `kv_role: kv_both` and run the benchmark once to store KV
   cache.
3. Restart vLLM with `kv_role: kv_consumer` and rerun the same benchmark to
   retrieve KV cache.

## 9. Control the LMCache Network Bandwidth

The bandwidth-control scripts are in:

```text
LMCache/examples/cachegen/bw_set/
```

- `limit_port.sh` applies a bandwidth limit to LMCache traffic. By default, it
  limits TCP traffic on the loopback interface (`lo`) with source or destination
  port `65434` to `6000mbit`.
- `close_limit.sh` removes the bandwidth limit from the loopback interface.

To change the bandwidth, edit the `LIMIT` value in `limit_port.sh` before
running it. The `INTERFACE` and `PORT` variables can also be changed if LMCache
uses a different interface or port.

Apply the configured bandwidth limit:

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen/bw_set
bash limit_port.sh
```

Inspect the active traffic-control rules:

```bash
tc qdisc show dev lo
tc class show dev lo
tc filter show dev lo
```

Remove the bandwidth limit after the experiment:

```bash
cd /workspace/KVCodec/LMCache/examples/cachegen/bw_set
bash close_limit.sh
```

These scripts use Linux `tc` and require `NET_ADMIN` capability. The Docker
command in Section 1 already enables it with `--cap-add=NET_ADMIN`.
