export LMCACHE_CONFIG_FILE=example.yaml
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONHASHSEED=0
vllm serve 01-ai/Yi-34B-200K \
    --port 8071 \
    --gpu-memory-utilization 0.85 \
    --tensor-parallel-size 2 \
    --trust-remote-code \
    --max_model_len 260100 \
    --max_num_batched_tokens 20000 \
    --enforce-eager \
    --no-enable-prefix-caching \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    # kv_consumer仅拉取，不存储； kv_producer存储不拉取；kv_both存储并拉取