export LMCACHE_CONFIG_FILE=example.yaml
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONHASHSEED=0
vllm serve meta-llama/Llama-3.3-70B-Instruct \
    --port 8071 \
    --gpu-memory-utilization 0.6 \
    --tensor-parallel-size 2 \
    --trust-remote-code \
    --max_model_len 240100 \
    --max_num_batched_tokens 20000  \
    --enforce-eager \
    --no-enable-prefix-caching \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer"}' \
    # kv_consumer only fetches, kv_producer only stores, and kv_both does both.
