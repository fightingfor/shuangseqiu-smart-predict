#!/bin/bash

# 双色球开奖比对脚本
# 使用方法: ./check_lottery.sh

echo "========================================"
echo "  双色球开奖比对"
echo "========================================"
echo ""
echo "运行时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 切换到脚本所在目录
cd "$(dirname "$0")"

# 激活虚拟环境（如果存在）
if [ -d "venv" ]; then
    echo "激活虚拟环境..."
    source venv/bin/activate
fi

# 检查Python是否安装
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到 python3，请先安装 Python 3"
    exit 1
fi

echo "========================================"
echo "开始比对开奖结果..."
echo "========================================"

python3 lottery_check.py

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "  比对完成！"
    echo "========================================"
    echo ""
    echo "查看比对结果:"
    echo "  cat lottery_check_results/开奖比对_当前.csv"
    echo ""
    echo "或在Excel中打开:"
    echo "  open lottery_check_results/开奖比对_当前.csv"
    echo ""
    echo "========================================"
else
    echo ""
    echo "错误: 开奖比对失败"
    echo "请查看日志文件: lottery_check.log"
    exit 1
fi
