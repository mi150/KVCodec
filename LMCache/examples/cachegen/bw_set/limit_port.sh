#!/bin/bash
INTERFACE="lo"
PORT="65435"
LIMIT="1000mbit" #1000 3000 6000 10000 20000 40000 100000 200000

# 1. 清理旧规则
tc qdisc del dev $INTERFACE root 2> /dev/null

# 2. 添加根队列
tc qdisc add dev $INTERFACE root handle 1: htb default 10

# 3. 添加默认不限速类别 (10Gbit)
tc class add dev $INTERFACE parent 1: classid 1:10 htb rate 10gbit

# 4. 添加受限类别
tc class add dev $INTERFACE parent 1: classid 1:2 htb rate $LIMIT ceil $LIMIT

# 5. 添加过滤器 (源端口和目的端口)
tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip sport $PORT 0xffff flowid 1:2
tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip dport $PORT 0xffff flowid 1:2

echo "已限制 $INTERFACE 接口上端口 $PORT 的带宽为 $LIMIT"
