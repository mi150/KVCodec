export LMCACHE_CONFIG_FILE=example_new.yaml
export CUDA_VISIBLE_DEVICES=5,6
export PYTHONHASHSEED=0
vllm serve LargeWorldModel/LWM-Text-Chat-1M \
    --port 8072 \
    --gpu-memory-utilization 0.8 \
    --tensor-parallel-size 2 \
    --trust-remote-code \
    --max_model_len 200000 \
    --max_num_batched_tokens 20000 \
    --enforce-eager \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer"}'
    # '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'