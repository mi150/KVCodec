# random_input_lens=(10000 20000 30000 60000 100000 150000 200000 250000)
# random_input_lens=(10000 20000 30000 60000 100000 150000 200000 250000 300000)
# random_input_lens=(10000 20000 30000 60000 100000 150000 200000 250000 300000 350000 400000 450000)
random_input_lens=(40000 80000 120000)
for random_input_len in "${random_input_lens[@]}"; do
    echo "开始测试 random-input-len: $random_input_len"
    python -m vllm.entrypoints.cli.main bench serve \
        --request-rate 1 \
        --model meta-llama/Llama-3.3-70B-Instruct  \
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
#     --model 01-ai/Yi-34B-200K  \
#     --port 8071  \
#     --dataset-name long_context \
#     --goodput ttft:200 \
#     --num-prompts 50 \
#     --long-context-discrete-lens "20000,40000,60000,80000,100000,120000,140000,160000,180000,200000,220000,240000,260000" \
#     --long-context-output-len 50