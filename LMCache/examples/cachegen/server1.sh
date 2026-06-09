export LMCACHE_CONFIG_FILE=example.yaml
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONHASHSEED=0
unset TRANSFORMERS_CACHE
export HF_HOME=/workspace/models/hf-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
MODEL_DIR=/workspace/models/hf-cache/hub/models--meta-llama--Llama-3.3/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b
export KV_CODEC_QUANT_WORKERS=32
export KV_CODEC_ENCODE_WORKERS=4
export KV_CODEC_LAYERWISE_WORKERS=3
export KV_CODEC_FFMPEG_THREADS=16
# export KV_CODEC_DUMP_VIDEO_DIR=/workspace/repos/vllm-10.2/LMCache/examples/cachegen/kvcodec_llama33_20k_all_worker0 
# export KV_CODEC_DUMP_VIDEO_LIMIT=27 
vllm serve "$MODEL_DIR" \
    --port 8071 \
    --gpu-memory-utilization 0.7 \
    --tensor-parallel-size 4 \
    --trust-remote-code \
    --max_model_len 120100 \
    --max_num_batched_tokens 20000  \
    --enforce-eager \
    --no-enable-prefix-caching \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    # kv_consumer仅拉取，不存储； kv_producer存储不拉取；kv_both存储并拉取