export LMCACHE_CONFIG_FILE=example.yaml
export CUDA_VISIBLE_DEVICES=1
export PYTHONHASHSEED=0
vllm serve LargeWorldModel/LWM-Text-Chat-1M \
    --port 8071 \
    --gpu-memory-utilization 0.6 \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --max_model_len 10240 \
    --kv-transfer-config \
    '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'