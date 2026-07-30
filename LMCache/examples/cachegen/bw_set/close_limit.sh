#!/bin/bash

# Network interface to update.
INTERFACE="lo"

echo "正在检查并清除 $INTERFACE 接口上的带宽限制规则..."

# Remove the root queue. Suppress the error when no rule exists.
tc qdisc del dev $INTERFACE root 2> /dev/null

if [ $? -eq 0 ]; then
    echo "✅ 成功：$INTERFACE 接口上的带宽限制已解除。"
else
    echo "ℹ️  提示：$INTERFACE 接口上原本没有活动的限制规则，无需清除。"
fi

# Display the resulting queue state.
echo "--- 当前 $INTERFACE 队列状态 ---"
tc qdisc show dev $INTERFACE
