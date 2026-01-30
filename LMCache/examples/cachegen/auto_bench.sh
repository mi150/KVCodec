#!/bin/bash

# 自动化带宽测试脚本
# 功能：遍历不同带宽设置，依次执行 limit_port -> server -> bench -> 清理

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 定义8种带宽（单位：mbit）
BANDWIDTHS=(1000 3000 6000 10000 20000 40000 100000 200000)

# 日志文件
LOG_DIR="$SCRIPT_DIR/bench_logs_kvcodec/lwm"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/auto_bench_$(date +%Y%m%d_%H%M%S).log"

# 定义接口和端口（与limit_port.sh保持一致）
INTERFACE="lo"
PORT="65434"

# 日志函数
log() {
    echo "[$(date '+%H:%M:%S')] $1" | tee -a "$MAIN_LOG"
}

# 设置带宽限制
set_bandwidth() {
    local limit=$1
    log "设置带宽: ${limit}mbit"
    
    # 清理旧规则
    tc qdisc del dev $INTERFACE root 2> /dev/null
    
    # 添加根队列
    tc qdisc add dev $INTERFACE root handle 1: htb default 10
    
    # 添加默认不限速类别 (10Gbit)
    tc class add dev $INTERFACE parent 1: classid 1:10 htb rate 10gbit
    
    # 添加受限类别
    tc class add dev $INTERFACE parent 1: classid 1:2 htb rate ${limit}mbit ceil ${limit}mbit
    
    # 添加过滤器 (源端口和目的端口)
    tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip sport $PORT 0xffff flowid 1:2
    tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip dport $PORT 0xffff flowid 1:2
}

# 清除带宽限制
clear_bandwidth() {
    tc qdisc del dev $INTERFACE root 2> /dev/null
}

# 检查并清理遗留进程
ensure_clean_env() {
    log "检查环境..."
    
    # 检查端口是否被占用
    if lsof -ti:8071 >/dev/null 2>&1; then
        log "发现端口8071被占用，清理中..."
        local pid=$(lsof -ti:8071)
        kill -9 $pid 2>/dev/null
        sleep 3
    fi
    
    # 清理所有vllm进程
    # if pgrep -f "vllm serve" >/dev/null 2>&1; then
    #     log "发现vllm残留进程，清理中..."
    #     pkill -9 -f "vllm serve" 2>/dev/null
    #     sleep 3
    # fi
}

# 启动server（只启动一次）
start_server() {
    # 确保环境干净
    ensure_clean_env
    
    log "启动 server1.sh..."
    
    # 在后台启动server，并将输出重定向到日志文件
    bash server1.sh > "$LOG_DIR/server.log" 2>&1 &
    SERVER_PID=$!
    
    # 检测server是否就绪（检查端口8071）
    local max_wait=300  # 最长等待5分钟
    local wait_time=0
    local check_interval=10
    
    log "等待server就绪（最长${max_wait}秒）..."
    
    while [ $wait_time -lt $max_wait ]; do
        # 检查进程是否还在运行
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            log "❌ Server进程异常退出"
            return 1
        fi
        
        # 检查端口是否可访问
        if curl -s http://localhost:8071/health > /dev/null 2>&1 || \
           curl -s http://localhost:8071/v1/models > /dev/null 2>&1; then
            log "✅ Server就绪 (用时${wait_time}秒)"
            return 0
        fi
        
        sleep $check_interval
        wait_time=$((wait_time + check_interval))
        
        # 每30秒报告一次进度
        if [ $((wait_time % 30)) -eq 0 ]; then
            log "等待中... (${wait_time}/${max_wait}秒)"
        fi
    done
    
    log "❌ Server启动超时"
    return 1
}

# Warmup
warmup() {
    log "开始warmup..."
    
    # 创建临时测试配置，使用较小的输入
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
        log "✅ Warmup完成"
        return 0
    else
        log "⚠️ Warmup异常，查看: $warmup_log"
        return 1
    fi
}

# 停止server
stop_server() {
    log "停止server及所有子进程..."
    
    # 方法1: 通过进程树杀死（如果有SERVER_PID）
    if [ -n "$SERVER_PID" ]; then
        # 杀死整个进程组
        pkill -P $SERVER_PID 2>/dev/null
        kill $SERVER_PID 2>/dev/null
        sleep 3
        
        # 强制杀死残留进程
        pkill -9 -P $SERVER_PID 2>/dev/null
        kill -9 $SERVER_PID 2>/dev/null
    fi
    
    # 方法2: 直接杀死所有vllm进程（确保清理干净）
    pkill -f "vllm serve.*8071" 2>/dev/null
    sleep 2
    pkill -9 -f "vllm serve.*8071" 2>/dev/null
    
    # 方法3: 通过端口杀死进程（最后保险）
    local pid_on_port=$(lsof -ti:8071 2>/dev/null)
    if [ -n "$pid_on_port" ]; then
        kill -9 $pid_on_port 2>/dev/null
    fi
    
    # 等待GPU内存释放
    log "等待GPU内存释放..."
    sleep 10
    
    # 验证端口是否真的释放了
    if lsof -ti:8071 >/dev/null 2>&1; then
        log "⚠️ 端口8071仍被占用"
    fi
    
    SERVER_PID=""
}

# 运行基准测试
run_bench() {
    local bw=$1
    log "开始运行基准测试..."
    
    local bench_log="$LOG_DIR/bench_${bw}mbit.log"
    
    # 运行bench_ttft.sh并保存输出
    bash bench_ttft.sh > "$bench_log" 2>&1
    
    if [ $? -eq 0 ]; then
        log "测试完成"
        return 0
    else
        log "⚠️ 测试异常，查看: $bench_log"
        return 1
    fi
}

# 主流程
main() {
    log "==== 开始自动化测试 (共${#BANDWIDTHS[@]}种带宽) ===="
    log "日志: $LOG_DIR"
    log ""
    
    # 第一步：启动server（只启动一次）
    log "==== 步骤1: 启动server ===="
    start_server
    if [ $? -ne 0 ]; then
        log "❌ Server启动失败，退出"
        return 1
    fi
    
    log ""
    
    # 第二步：Warmup
    log "==== 步骤2: Warmup ===="
    warmup
    if [ $? -ne 0 ]; then
        log "⚠️ Warmup失败，但继续测试"
    fi

    warmup
    if [ $? -ne 0 ]; then
        log "⚠️ Warmup失败，但继续测试"
    fi
    
    log ""
    log "==== 步骤3: 开始带宽测试 ===="
    
    # 第三步：遍历每种带宽进行测试
    for i in "${!BANDWIDTHS[@]}"; do
        local bw=${BANDWIDTHS[$i]}
        local num=$((i+1))
        
        log ""
        log "[$num/${#BANDWIDTHS[@]}] 测试带宽: ${bw}mbit"
        
        # 设置带宽限制
        set_bandwidth $bw
        if [ $? -ne 0 ]; then
            log "❌ 设置带宽失败，跳过"
            continue
        fi
        
        # 运行基准测试
        run_bench $bw
        
        # 清除带宽限制
        clear_bandwidth
        
        log "✅ ${bw}mbit 完成"
        
        # 等待一段时间再进行下一个测试
        if [ $num -lt ${#BANDWIDTHS[@]} ]; then
            log "等待30秒..."
            sleep 30
        fi
    done
    
    log ""
    log "==== 步骤4: 关闭server ===="
    stop_server
    
    log ""
    log "==== 全部完成！日志: $LOG_DIR ===="
}

# 清理函数（Ctrl+C时调用）
cleanup() {
    log ""
    log "⚠️ 中断，清理中..."
    stop_server
    clear_bandwidth
    log "已退出"
    exit 1
}

# 捕获Ctrl+C信号
trap cleanup SIGINT SIGTERM

# 执行主流程
main

exit 0
