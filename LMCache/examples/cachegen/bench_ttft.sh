random_input_lens=(20000 40000 60000)

for random_input_len in "${random_input_lens[@]}"; do
    python -m vllm.entrypoints.cli.main bench serve \
        --request-rate 1 \
        --model LargeWorldModel/LWM-Text-Chat-1M  \
        --port 8071  \
        --dataset-name random \
        --goodput ttft:200 \
        --num-prompts 1 \
        --random_output_len 10 \
        --random-input-len $random_input_len
done

# echo "Starting multi-request benchmark"
# python -m vllm.entrypoints.cli.main bench serve \
#     --request-rate 0.1 \
#     --model LargeWorldModel/LWM-Text-Chat-1M \
#     --port 8071  \
#     --dataset-name long_context \
#     --goodput ttft:200 \
#     --num-prompts 50 \
#     --long-context-discrete-lens "20000,40000,60000,80000,100000,120000,140000,160000,180000,200000,220000,240000" \
#     --long-context-output-len 50
