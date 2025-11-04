#!/bin/bash

# 双色球智能推荐系统一键运行脚本
# 使用方法: ./run_smart.sh

echo "========================================"
echo "  双色球智能推荐系统"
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
echo "步骤1: 检查历史数据"
echo "========================================"
if [ ! -f "data/ssq_history.csv" ]; then
    echo "警告: 未找到历史数据文件"
    echo "正在获取历史数据..."
    python3 api_data_crawler_incremental.py
    if [ $? -ne 0 ]; then
        echo "错误: 数据获取失败"
        exit 1
    fi
else
    echo "✓ 历史数据文件存在"
fi

echo ""
echo "========================================"
echo "步骤2: 运行智能推荐系统"
echo "========================================"
python3 smart_recommendation.py

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "  智能推荐完成！"
    echo "========================================"
    echo ""
    echo "推荐结果保存位置:"
    echo "  → smart_recommendations/"
    echo ""
    echo "包含以下推荐策略:"
    echo "  1. 号码分散策略 - 避开热门组合"
    echo "  2. 均衡分布策略 - 奇偶大小均衡"
    echo "  3. 个性化推荐 - 支持幸运数字"
    echo ""
    echo "查看结果: ls -lh smart_recommendations/"
    echo "========================================"
else
    echo ""
    echo "错误: 智能推荐系统运行失败"
    echo "请查看日志文件: smart_recommendation.log"
    exit 1
fi
