#!/bin/bash

# Run the benchmark across multiple bandwidth limits.

# Resolve paths relative to this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Bandwidth limits in Mbit/s.
BANDWIDTHS=(1000 3000 6000 10000 20000 40000 100000 200000)

# Benchmark logs.
LOG_DIR="$SCRIPT_DIR/bench_logs_kvcodec/lwm"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/auto_bench_$(date +%Y%m%d_%H%M%S).log"

# Keep these values aligned with limit_port.sh.
INTERFACE="lo"
PORT="65434"

# Write to both stdout and the aggregate log.
log() {
    echo "[$(date '+%H:%M:%S')] $1" | tee -a "$MAIN_LOG"
}

# Configure a bandwidth limit for the benchmark port.
set_bandwidth() {
    local limit=$1
    log "Setting bandwidth: ${limit} Mbit/s"
    
    # Remove existing rules before applying the new limit.
    tc qdisc del dev $INTERFACE root 2> /dev/null
    
    # Add the root queue and traffic classes.
    tc qdisc add dev $INTERFACE root handle 1: htb default 10
    
    # The default class remains effectively unlimited at 10 Gbit.
    tc class add dev $INTERFACE parent 1: classid 1:10 htb rate 10gbit
    
    # Apply the requested rate to matching traffic.
    tc class add dev $INTERFACE parent 1: classid 1:2 htb rate ${limit}mbit ceil ${limit}mbit
    
    # Match both source and destination ports.
    tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip sport $PORT 0xffff flowid 1:2
    tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip dport $PORT 0xffff flowid 1:2
}

# Remove the bandwidth limit.
clear_bandwidth() {
    tc qdisc del dev $INTERFACE root 2> /dev/null
}

# Clean up processes and ports left by earlier runs.
ensure_clean_env() {
    log "Checking environment..."
    
    # Release the benchmark port if it is still in use.
    if lsof -ti:8071 >/dev/null 2>&1; then
        log "Port 8071 is in use; cleaning up..."
        local pid=$(lsof -ti:8071)
        kill -9 $pid 2>/dev/null
        sleep 3
    fi
    
    # if pgrep -f "vllm serve" >/dev/null 2>&1; then
    #     pkill -9 -f "vllm serve" 2>/dev/null
    #     sleep 3
    # fi
}

# Start the server once for the complete benchmark sweep.
start_server() {
    # Start from a clean process and port state.
    ensure_clean_env
    
    log "Starting server1.sh..."
    
    # Run the server in the background and capture its output.
    bash server1.sh > "$LOG_DIR/server.log" 2>&1 &
    SERVER_PID=$!
    
    # Wait for the server port to become ready.
    local max_wait=300  # Maximum wait: five minutes.
    local wait_time=0
    local check_interval=10
    
    log "Waiting up to ${max_wait} seconds for the server..."
    
    while [ $wait_time -lt $max_wait ]; do
        # Fail early if the server process exits.
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            log "❌ Server process exited unexpectedly"
            return 1
        fi
        
        # A listening port indicates that the server is ready.
        if curl -s http://localhost:8071/health > /dev/null 2>&1 || \
           curl -s http://localhost:8071/v1/models > /dev/null 2>&1; then
            log "✅ Server ready after ${wait_time} seconds"
            return 0
        fi
        
        sleep $check_interval
        wait_time=$((wait_time + check_interval))
        
        # Report progress every 30 seconds.
        if [ $((wait_time % 30)) -eq 0 ]; then
            log "Still waiting... (${wait_time}/${max_wait} seconds)"
        fi
    done
    
    log "❌ Server startup timed out"
    return 1
}

# Warmup
warmup() {
    log "Starting warmup..."
    
    # Use a smaller temporary input for warmup.
    local warmup_log="$LOG_DIR/warmup.log"
    
    python -m vllm.entrypoints.cli.main bench serve \
        --request-rate 1 \
        --model LargeWorldModel/LWM-Text-Chat-1M \
        --port 8071 \
        --dataset-name random \
        --goodput ttft:200 \
        --num-prompts 1 \
        --random_output_len 10 \
        --random-input-len 20000 >> "$warmup_log" 2>&1
    
    if [ $? -eq 0 ]; then
        log "✅ Warmup completed"
        return 0
    else
        log "⚠️ Warmup failed; see: $warmup_log"
        return 1
    fi
}

# Stop the server and its child processes.
stop_server() {
    log "Stopping the server and all child processes..."
    
    # Prefer terminating the recorded server process group.
    if [ -n "$SERVER_PID" ]; then
        # Terminate the complete process group.
        pkill -P $SERVER_PID 2>/dev/null
        kill $SERVER_PID 2>/dev/null
        sleep 3
        
        # Force termination if graceful shutdown fails.
        pkill -9 -P $SERVER_PID 2>/dev/null
        kill -9 $SERVER_PID 2>/dev/null
    fi
    
    # Remove any remaining vLLM processes.
    pkill -f "vllm serve.*8071" 2>/dev/null
    sleep 2
    pkill -9 -f "vllm serve.*8071" 2>/dev/null
    
    # Use the listening port as a final cleanup fallback.
    local pid_on_port=$(lsof -ti:8071 2>/dev/null)
    if [ -n "$pid_on_port" ]; then
        kill -9 $pid_on_port 2>/dev/null
    fi
    
    # Allow time for GPU memory to be released.
    log "Waiting for GPU memory to be released..."
    sleep 10
    
    # Verify that the benchmark port was released.
    if lsof -ti:8071 >/dev/null 2>&1; then
        log "⚠️ Port 8071 is still in use"
    fi
    
    SERVER_PID=""
}

# Run one benchmark iteration.
run_bench() {
    local bw=$1
    log "Starting benchmark..."
    
    local bench_log="$LOG_DIR/bench_${bw}mbit.log"
    
    # Capture the benchmark output in its per-run log.
    bash bench_ttft.sh > "$bench_log" 2>&1
    
    if [ $? -eq 0 ]; then
        log "Benchmark completed"
        return 0
    else
        log "⚠️ Benchmark failed; see: $bench_log"
        return 1
    fi
}

# Main benchmark workflow.
main() {
    log "==== Starting automated benchmark (${#BANDWIDTHS[@]} bandwidths) ===="
    log "Logs: $LOG_DIR"
    log ""
    
    # Start the shared server.
    log "==== Step 1: Start server ===="
    start_server
    if [ $? -ne 0 ]; then
        log "❌ Server startup failed; exiting"
        return 1
    fi
    
    log ""
    
    # Warm up the server.
    log "==== Step 2: Warmup ===="
    warmup
    if [ $? -ne 0 ]; then
        log "⚠️ Warmup failed; continuing with the benchmark"
    fi

    warmup
    if [ $? -ne 0 ]; then
        log "⚠️ Warmup failed; continuing with the benchmark"
    fi
    
    log ""
    log "==== Step 3: Run bandwidth benchmarks ===="
    
    # Benchmark every configured bandwidth.
    for i in "${!BANDWIDTHS[@]}"; do
        local bw=${BANDWIDTHS[$i]}
        local num=$((i+1))
        
        log ""
        log "[$num/${#BANDWIDTHS[@]}] Testing bandwidth: ${bw} Mbit/s"
        
        # Apply the current bandwidth limit.
        set_bandwidth $bw
        if [ $? -ne 0 ]; then
            log "❌ Failed to set bandwidth; skipping"
            continue
        fi
        
        # Run the benchmark.
        run_bench $bw
        
        # Clear the limit before the next iteration.
        clear_bandwidth
        
        log "✅ ${bw} Mbit/s completed"
        
        # Leave a short gap between benchmark runs.
        if [ $num -lt ${#BANDWIDTHS[@]} ]; then
            log "Waiting 30 seconds..."
            sleep 30
        fi
    done
    
    log ""
    log "==== Step 4: Stop server ===="
    stop_server
    
    log ""
    log "==== All benchmarks completed. Logs: $LOG_DIR ===="
}

# Clean up when interrupted.
cleanup() {
    log ""
    log "⚠️ Interrupted; cleaning up..."
    stop_server
    clear_bandwidth
    log "Exited"
    exit 1
}

# Handle Ctrl+C.
trap cleanup SIGINT SIGTERM

# Execute the workflow.
main

exit 0
