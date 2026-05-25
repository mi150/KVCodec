unset TRANSFORMERS_CACHE
export HF_HOME=/workspace/models/hf-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
MODEL_DIR=/workspace/models/hf-cache/hub/models--meta-llama--Llama-3.3/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b
# random_input_lens=(10000 20000 30000 60000 100000 150000 200000 250000)
# random_input_lens=(10000 20000 30000 60000 100000 150000 200000 250000 300000)
# random_input_lens=(10000 20000 30000 60000 100000 150000 200000 250000 300000 350000 400000 450000)
random_input_lens=(20000)
for random_input_len in "${random_input_lens[@]}"; do
    echo "开始测试 random-input-len: $random_input_len"
    python -m vllm.entrypoints.cli.main bench serve \
        --request-rate 1 \
        --model "$MODEL_DIR"  \
        --port 8071  \
        --dataset-name random \
        --goodput ttft:200 \
        --num-prompts 1 \
        --random_output_len 10 \
        --random-input-len $random_input_len
    echo "测试完成 random-input-len: $random_input_len"
done
echo "所有基准测试完成！"

# echo "开始多请求测试"
# python -m vllm.entrypoints.cli.main bench serve \
#     --request-rate 0.1 \
#     --model LargeWorldModel/LWM-Text-Chat-1M \
#     --port 8071  \
#     --dataset-name long_context \
#     --goodput ttft:200 \
#     --num-prompts 50 \
#     --long-context-discrete-lens "20000,40000,60000,80000,100000,120000,140000,160000,180000,200000,220000,240000" \
#     --long-context-output-len 50

# echo "开始多请求测试"
# python -m vllm.entrypoints.cli.main bench serve \
#     --request-rate 0.2 \
#     --model LargeWorldModel/LWM-Text-Chat-1M \
#     --port 8071  \
#     --dataset-name long_context \
#     --goodput ttft:200 \
#     --num-prompts 50 \
#     --long-context-discrete-lens "20000,40000,60000,80000,100000,120000,140000,160000,180000,200000,220000,240000" \
#     --long-context-output-len 50
