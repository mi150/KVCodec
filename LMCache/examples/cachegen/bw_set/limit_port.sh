#!/bin/bash
INTERFACE="lo"
PORT="65434"
LIMIT="6000mbit" #1000 3000 6000 10000 20000 40000 100000 200000

# 1. Remove existing rules.
tc qdisc del dev $INTERFACE root 2> /dev/null

# 2. Add the root queue.
tc qdisc add dev $INTERFACE root handle 1: htb default 10

# 3. Add the default unlimited class (10 Gbit).
tc class add dev $INTERFACE parent 1: classid 1:10 htb rate 10gbit

# 4. Add the bandwidth-limited class.
tc class add dev $INTERFACE parent 1: classid 1:2 htb rate $LIMIT ceil $LIMIT

# 5. Filter traffic by source and destination port.
tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip sport $PORT 0xffff flowid 1:2
tc filter add dev $INTERFACE protocol ip parent 1:0 prio 1 u32 match ip dport $PORT 0xffff flowid 1:2

echo "已限制 $INTERFACE 接口上端口 $PORT 的带宽为 $LIMIT"
