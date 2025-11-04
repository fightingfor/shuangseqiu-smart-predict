#!/bin/bash

# 双色球历史数据更新脚本
# 使用方法: ./update_data.sh
# 功能: 从官方API增量获取最新开奖数据

echo "========================================"
echo "  双色球历史数据更新"
echo "========================================"
echo ""
echo "更新时间: $(date '+%Y-%m-%d %H:%M:%S')"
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

# 检查数据文件
echo "========================================"
echo "检查本地数据状态"
echo "========================================"
if [ -f "data/ssq_history.csv" ]; then
    # 获取文件行数（减1是因为有标题行）
    line_count=$(($(wc -l < data/ssq_history.csv) - 1))
    echo "✓ 本地数据文件存在"
    echo "  当前期数: ${line_count} 期"
    echo "  文件大小: $(ls -lh data/ssq_history.csv | awk '{print $5}')"
    echo ""
else
    echo "! 本地数据文件不存在，将进行首次获取"
    echo ""
fi

# 运行增量更新
echo "========================================"
echo "开始更新数据..."
echo "========================================"
python3 api_data_crawler_incremental.py

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "  数据更新完成！"
    echo "========================================"
    echo ""
    
    # 显示更新后的数据信息
    if [ -f "data/ssq_history.csv" ]; then
        new_line_count=$(($(wc -l < data/ssq_history.csv) - 1))
        echo "✓ 更新后期数: ${new_line_count} 期"
        echo "✓ 文件大小: $(ls -lh data/ssq_history.csv | awk '{print $5}')"
        echo "✓ 保存位置: data/ssq_history.csv"
        
        # 显示最新一期数据
        echo ""
        echo "最新开奖数据:"
        tail -n 1 data/ssq_history.csv
    fi
    
    echo ""
    echo "========================================"
else
    echo ""
    echo "错误: 数据更新失败"
    echo "请查看日志文件: ssq_data_crawler.log"
    exit 1
fi
