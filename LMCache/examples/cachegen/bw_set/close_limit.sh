#!/bin/bash

# 定义接口
INTERFACE="lo"

echo "正在检查并清除 $INTERFACE 接口上的带宽限制规则..."

# 删除根队列规则
# 2> /dev/null 用于隐藏"如果规则不存在时"报的错误信息，保持输出整洁
tc qdisc del dev $INTERFACE root 2> /dev/null

if [ $? -eq 0 ]; then
    echo "✅ 成功：$INTERFACE 接口上的带宽限制已解除。"
else
    echo "ℹ️  提示：$INTERFACE 接口上原本没有活动的限制规则，无需清除。"
fi

# 验证当前状态（可选）
echo "--- 当前 $INTERFACE 队列状态 ---"
tc qdisc show dev $INTERFACE
