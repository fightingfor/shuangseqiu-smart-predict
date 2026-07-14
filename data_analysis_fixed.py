#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球数据分析脚本 (修复版)
分析双色球历史数据，生成各种统计结果
确保所有球号字段为正确的两位数字符串格式
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
import json
from datetime import datetime
from collections import Counter

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("ssq_analysis.log")
    ]
)
logger = logging.getLogger(__name__)

class ShuangseqiuAnalyzer:
    def __init__(self):
        """初始化分析器"""
        self.data_dir = "data"
        self.analysis_dir = "analysis_results"
        os.makedirs(self.analysis_dir, exist_ok=True)
        
        # 加载最新数据
        self.load_latest_data()
        
        # 红球和蓝球的范围
        self.red_ball_range = range(1, 34)  # 1-33
        self.blue_ball_range = range(1, 17)  # 1-16
    
    def load_latest_data(self):
        """加载最新的数据文件"""
        try:
            # 查找最新的数据文件
            data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv') and 'ssq_history' in f]
            if not data_files:
                raise FileNotFoundError("未找到数据文件")
            
            # 按修改时间排序，选择最新的文件
            latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(self.data_dir, x)))[-1]
            data_file = os.path.join(self.data_dir, latest_file)
            
            logger.info(f"使用数据文件: {data_file}")
            self.data = pd.read_csv(data_file)
            
            # 确保期号列是字符串类型
            if '期号' in self.data.columns:
                self.data['期号'] = self.data['期号'].astype(str)
            
            logger.info(f"成功加载数据，共 {len(self.data)} 条记录")
            return True
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            return False
    
    def preprocess_data(self):
        """预处理数据"""
        try:
            # 确保红球和蓝球列的数据类型是整数，然后转为两位字符串
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.data.columns:
                    # 先转为整数，再转为两位字符串
                    self.data[col] = self.data[col].astype(int).astype(str).str.zfill(2)
            
            if '蓝球' in self.data.columns:
                # 先转为整数，再转为两位字符串
                self.data['蓝球'] = self.data['蓝球'].astype(int).astype(str).str.zfill(2)
            
            # 转换日期列
            if '开奖日期' in self.data.columns:
                self.data['开奖日期'] = pd.to_datetime(self.data['开奖日期'])
            
            logger.info("数据预处理完成")
            return True
        except Exception as e:
            logger.error(f"数据预处理时出错: {e}")
            return False
    
    def analyze_frequency(self):
        """分析号码出现频率"""
        try:
            # 分析红球频率
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.data.columns:
                    red_balls.extend(self.data[col].tolist())
            
            red_counter = Counter(red_balls)
            total_red = len(red_balls)
            
            red_freq = []
            for i in self.red_ball_range:
                # 确保球号是两位字符串
                ball = str(i).zfill(2)
                count = red_counter.get(ball, 0)
                freq = count / total_red
                red_freq.append({
                    '红球号码': ball,
                    '出现次数': count,
                    '出现频率': freq
                })
            
            red_freq_df = pd.DataFrame(red_freq)
            
            # 分析蓝球频率
            if '蓝球' in self.data.columns:
                blue_balls = self.data['蓝球'].tolist()
                blue_counter = Counter(blue_balls)
                total_blue = len(blue_balls)
                
                blue_freq = []
                for i in self.blue_ball_range:
                    # 确保球号是两位字符串
                    ball = str(i).zfill(2)
                    count = blue_counter.get(ball, 0)
                    freq = count / total_blue
                    blue_freq.append({
                        '蓝球号码': ball,
                        '出现次数': count,
                        '出现频率': freq
                    })
                
                blue_freq_df = pd.DataFrame(blue_freq)
            else:
                blue_freq_df = pd.DataFrame()
            
            # 保存频率数据
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            red_freq_df.to_csv(red_freq_file, index=False, encoding='utf-8-sig')
            
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            blue_freq_df.to_csv(blue_freq_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"频率分析完成，结果已保存至 {red_freq_file} 和 {blue_freq_file}")
            
            # 可视化频率
            self.visualize_frequency(red_freq_df, blue_freq_df)
            
            return red_freq_df, blue_freq_df
        except Exception as e:
            logger.error(f"频率分析时出错: {e}")
            return None, None
    
    def visualize_frequency(self, red_freq_df, blue_freq_df):
        """可视化频率分析结果"""
        try:
            # 设置图表风格
            sns.set(style="whitegrid")
            
            # 红球频率可视化
            plt.figure(figsize=(12, 6))
            ax = sns.barplot(x='红球号码', y='出现频率', data=red_freq_df)
            plt.title('红球出现频率分布')
            plt.xlabel('红球号码')
            plt.ylabel('出现频率')
            plt.xticks(rotation=90)
            
            # 保存图表
            red_freq_plot = os.path.join(self.analysis_dir, 'red_ball_frequency.png')
            plt.tight_layout()
            plt.savefig(red_freq_plot)
            plt.close()
            
            # 蓝球频率可视化
            if not blue_freq_df.empty:
                plt.figure(figsize=(10, 5))
                ax = sns.barplot(x='蓝球号码', y='出现频率', data=blue_freq_df)
                plt.title('蓝球出现频率分布')
                plt.xlabel('蓝球号码')
                plt.ylabel('出现频率')
                plt.xticks(rotation=90)
                
                # 保存图表
                blue_freq_plot = os.path.join(self.analysis_dir, 'blue_ball_frequency.png')
                plt.tight_layout()
                plt.savefig(blue_freq_plot)
                plt.close()
            
            logger.info(f"频率可视化完成，图表已保存")
            return True
        except Exception as e:
            logger.error(f"频率可视化时出错: {e}")
            return False
    
    def analyze_distribution(self):
        """分析号码分布特征"""
        try:
            # 红球区间分布
            red_zone_counts = {'small': 0, 'middle': 0, 'large': 0}
            
            # 红球奇偶分布
            red_parity_counts = {'odd': 0, 'even': 0}
            
            # 蓝球区间分布
            blue_zone_counts = {'front': 0, 'back': 0}
            
            # 蓝球奇偶分布
            blue_parity_counts = {'odd': 0, 'even': 0}
            
            # 统计每期数据
            for _, row in self.data.iterrows():
                # 红球区间和奇偶
                for i in range(1, 7):
                    col = f'红球{i}'
                    if col in row:
                        # 确保球号是整数
                        ball = int(row[col])
                        
                        # 区间
                        if 1 <= ball <= 11:
                            red_zone_counts['small'] += 1
                        elif 12 <= ball <= 22:
                            red_zone_counts['middle'] += 1
                        elif 23 <= ball <= 33:
                            red_zone_counts['large'] += 1
                        
                        # 奇偶
                        if ball % 2 == 1:
                            red_parity_counts['odd'] += 1
                        else:
                            red_parity_counts['even'] += 1
                
                # 蓝球区间和奇偶
                if '蓝球' in row:
                    # 确保球号是整数
                    ball = int(row['蓝球'])
                    
                    # 区间
                    if 1 <= ball <= 8:
                        blue_zone_counts['front'] += 1
                    elif 9 <= ball <= 16:
                        blue_zone_counts['back'] += 1
                    
                    # 奇偶
                    if ball % 2 == 1:
                        blue_parity_counts['odd'] += 1
                    else:
                        blue_parity_counts['even'] += 1
            
            # 计算比例
            total_red = sum(red_zone_counts.values())
            red_zone_ratio = {k: v / total_red for k, v in red_zone_counts.items()}
            
            total_red_parity = sum(red_parity_counts.values())
            red_parity_ratio = {k: v / total_red_parity for k, v in red_parity_counts.items()}
            
            total_blue = sum(blue_zone_counts.values())
            blue_zone_ratio = {k: v / total_blue for k, v in blue_zone_counts.items()}
            
            total_blue_parity = sum(blue_parity_counts.values())
            blue_parity_ratio = {k: v / total_blue_parity for k, v in blue_parity_counts.items()}
            
            # 整合结果
            distribution_data = {
                'red_zone_counts': red_zone_counts,
                'red_zone_ratio': red_zone_ratio,
                'red_parity_counts': red_parity_counts,
                'red_parity_ratio': red_parity_ratio,
                'blue_zone_counts': blue_zone_counts,
                'blue_zone_ratio': blue_zone_ratio,
                'blue_parity_counts': blue_parity_counts,
                'blue_parity_ratio': blue_parity_ratio
            }
            
            # 转换为DataFrame
            distribution_rows = []
            for feature, value in distribution_data.items():
                distribution_rows.append({
                    '特征': feature,
                    '值': json.dumps(value)
                })
            
            distribution_df = pd.DataFrame(distribution_rows)
            
            # 保存分布数据
            distribution_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            distribution_df.to_csv(distribution_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"分布分析完成，结果已保存至 {distribution_file}")
            
            # 可视化分布
            self.visualize_distribution(distribution_data)
            
            return distribution_data
        except Exception as e:
            logger.error(f"分布分析时出错: {e}")
            return None
    
    def visualize_distribution(self, distribution_data):
        """可视化分布分析结果"""
        try:
            # 设置图表风格
            sns.set(style="whitegrid")
            
            # 红球区间分布
            plt.figure(figsize=(10, 6))
            red_zone_df = pd.DataFrame({
                '区间': list(distribution_data['red_zone_counts'].keys()),
                '数量': list(distribution_data['red_zone_counts'].values()),
                '比例': [f"{v:.2%}" for v in distribution_data['red_zone_ratio'].values()]
            })
            ax = sns.barplot(x='区间', y='数量', data=red_zone_df)
            
            # 添加数值标签
            for i, p in enumerate(ax.patches):
                ax.annotate(f"{p.get_height()}\n({red_zone_df['比例'][i]})",
                           (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha = 'center', va = 'center',
                           xytext = (0, 10),
                           textcoords = 'offset points')
            
            plt.title('红球区间分布')
            plt.xlabel('区间 (小:1-11, 中:12-22, 大:23-33)')
            plt.ylabel('数量')
            
            # 保存图表
            red_zone_plot = os.path.join(self.analysis_dir, 'red_zone_distribution.png')
            plt.tight_layout()
            plt.savefig(red_zone_plot)
            plt.close()
            
            # 红球奇偶分布
            plt.figure(figsize=(8, 6))
            red_parity_df = pd.DataFrame({
                '奇偶': list(distribution_data['red_parity_counts'].keys()),
                '数量': list(distribution_data['red_parity_counts'].values()),
                '比例': [f"{v:.2%}" for v in distribution_data['red_parity_ratio'].values()]
            })
            ax = sns.barplot(x='奇偶', y='数量', data=red_parity_df)
            
            # 添加数值标签
            for i, p in enumerate(ax.patches):
                ax.annotate(f"{p.get_height()}\n({red_parity_df['比例'][i]})",
                           (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha = 'center', va = 'center',
                           xytext = (0, 10),
                           textcoords = 'offset points')
            
            plt.title('红球奇偶分布')
            plt.xlabel('奇偶')
            plt.ylabel('数量')
            
            # 保存图表
            red_parity_plot = os.path.join(self.analysis_dir, 'red_parity_distribution.png')
            plt.tight_layout()
            plt.savefig(red_parity_plot)
            plt.close()
            
            # 蓝球区间分布
            plt.figure(figsize=(8, 6))
            blue_zone_df = pd.DataFrame({
                '区间': list(distribution_data['blue_zone_counts'].keys()),
                '数量': list(distribution_data['blue_zone_counts'].values()),
                '比例': [f"{v:.2%}" for v in distribution_data['blue_zone_ratio'].values()]
            })
            ax = sns.barplot(x='区间', y='数量', data=blue_zone_df)
            
            # 添加数值标签
            for i, p in enumerate(ax.patches):
                ax.annotate(f"{p.get_height()}\n({blue_zone_df['比例'][i]})",
                           (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha = 'center', va = 'center',
                           xytext = (0, 10),
                           textcoords = 'offset points')
            
            plt.title('蓝球区间分布')
            plt.xlabel('区间 (前:1-8, 后:9-16)')
            plt.ylabel('数量')
            
            # 保存图表
            blue_zone_plot = os.path.join(self.analysis_dir, 'blue_zone_distribution.png')
            plt.tight_layout()
            plt.savefig(blue_zone_plot)
            plt.close()
            
            # 蓝球奇偶分布
            plt.figure(figsize=(8, 6))
            blue_parity_df = pd.DataFrame({
                '奇偶': list(distribution_data['blue_parity_counts'].keys()),
                '数量': list(distribution_data['blue_parity_counts'].values()),
                '比例': [f"{v:.2%}" for v in distribution_data['blue_parity_ratio'].values()]
            })
            ax = sns.barplot(x='奇偶', y='数量', data=blue_parity_df)
            
            # 添加数值标签
            for i, p in enumerate(ax.patches):
                ax.annotate(f"{p.get_height()}\n({blue_parity_df['比例'][i]})",
                           (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha = 'center', va = 'center',
                           xytext = (0, 10),
                           textcoords = 'offset points')
            
            plt.title('蓝球奇偶分布')
            plt.xlabel('奇偶')
            plt.ylabel('数量')
            
            # 保存图表
            blue_parity_plot = os.path.join(self.analysis_dir, 'blue_parity_distribution.png')
            plt.tight_layout()
            plt.savefig(blue_parity_plot)
            plt.close()
            
            logger.info(f"分布可视化完成，图表已保存")
            return True
        except Exception as e:
            logger.error(f"分布可视化时出错: {e}")
            return False
    
    def analyze_consecutive_numbers(self):
        """分析连号情况"""
        try:
            consecutive_counts = []
            
            # 统计每期数据
            for _, row in self.data.iterrows():
                # 获取红球号码
                red_balls = []
                for i in range(1, 7):
                    col = f'红球{i}'
                    if col in row:
                        # 确保球号是整数
                        ball = int(row[col])
                        red_balls.append(ball)
                
                # 排序
                red_balls.sort()
                
                # 统计连号数量
                consecutive_count = 0
                for i in range(len(red_balls) - 1):
                    if red_balls[i + 1] - red_balls[i] == 1:
                        consecutive_count += 1
                
                consecutive_counts.append(consecutive_count)
            
            # 统计各连号数量的出现次数
            counter = Counter(consecutive_counts)
            total = len(consecutive_counts)
            
            # 转换为DataFrame
            consecutive_rows = []
            for count in range(6):  # 0-5个连号
                consecutive_rows.append({
                    '连号数量': count,
                    '出现次数': counter.get(count, 0),
                    '出现比例': counter.get(count, 0) / total
                })
            
            consecutive_df = pd.DataFrame(consecutive_rows)
            
            # 保存连号数据
            consecutive_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            consecutive_df.to_csv(consecutive_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"连号分析完成，结果已保存至 {consecutive_file}")
            
            # 可视化连号
            self.visualize_consecutive(consecutive_df)
            
            return consecutive_df
        except Exception as e:
            logger.error(f"连号分析时出错: {e}")
            return None
    
    def visualize_consecutive(self, consecutive_df):
        """可视化连号分析结果"""
        try:
            # 设置图表风格
            sns.set(style="whitegrid")
            
            # 连号分布
            plt.figure(figsize=(10, 6))
            ax = sns.barplot(x='连号数量', y='出现比例', data=consecutive_df)
            
            # 添加数值标签
            for i, p in enumerate(ax.patches):
                ax.annotate(f"{consecutive_df['出现次数'][i]}\n({p.get_height():.2%})",
                           (p.get_x() + p.get_width() / 2., p.get_height()),
                           ha = 'center', va = 'center',
                           xytext = (0, 10),
                           textcoords = 'offset points')
            
            plt.title('红球连号分布')
            plt.xlabel('连号数量')
            plt.ylabel('出现比例')
            
            # 保存图表
            consecutive_plot = os.path.join(self.analysis_dir, 'consecutive_distribution.png')
            plt.tight_layout()
            plt.savefig(consecutive_plot)
            plt.close()
            
            logger.info(f"连号可视化完成，图表已保存")
            return True
        except Exception as e:
            logger.error(f"连号可视化时出错: {e}")
            return False
    
    def analyze_sum_statistics(self):
        """分析和值统计"""
        try:
            sum_values = []
            
            # 统计每期数据
            for _, row in self.data.iterrows():
                # 获取红球号码
                red_balls = []
                for i in range(1, 7):
                    col = f'红球{i}'
                    if col in row:
                        # 确保球号是整数
                        ball = int(row[col])
                        red_balls.append(ball)
                
                # 计算和值
                sum_value = sum(red_balls)
                sum_values.append(sum_value)
            
            # 计算统计量
            sum_min = min(sum_values)
            sum_max = max(sum_values)
            sum_mean = np.mean(sum_values)
            sum_median = np.median(sum_values)
            sum_std = np.std(sum_values)
            
            # 转换为DataFrame
            sum_rows = [
                {'统计量': '最小值', '值': sum_min},
                {'统计量': '最大值', '值': sum_max},
                {'统计量': '平均值', '值': sum_mean},
                {'统计量': '中位数', '值': sum_median},
                {'统计量': '标准差', '值': sum_std}
            ]
            
            sum_stats_df = pd.DataFrame(sum_rows)
            
            # 保存和值统计数据
            sum_stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            sum_stats_df.to_csv(sum_stats_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"和值统计完成，结果已保存至 {sum_stats_file}")
            
            # 可视化和值
            self.visualize_sum(sum_values)
            
            return sum_stats_df
        except Exception as e:
            logger.error(f"和值统计时出错: {e}")
            return None
    
    def visualize_sum(self, sum_values):
        """可视化和值分析结果"""
        try:
            # 设置图表风格
            sns.set(style="whitegrid")
            
            # 和值分布
            plt.figure(figsize=(12, 6))
            ax = sns.histplot(sum_values, kde=True, bins=30)
            
            plt.title('红球和值分布')
            plt.xlabel('和值')
            plt.ylabel('频数')
            
            # 添加统计信息
            plt.axvline(np.mean(sum_values), color='r', linestyle='--', label=f'平均值: {np.mean(sum_values):.2f}')
            plt.axvline(np.median(sum_values), color='g', linestyle='-.', label=f'中位数: {np.median(sum_values):.2f}')
            plt.legend()
            
            # 保存图表
            sum_plot = os.path.join(self.analysis_dir, 'sum_distribution.png')
            plt.tight_layout()
            plt.savefig(sum_plot)
            plt.close()
            
            logger.info(f"和值可视化完成，图表已保存")
            return True
        except Exception as e:
            logger.error(f"和值可视化时出错: {e}")
            return False
    
    def analyze_correlations(self):
        """分析号码相关性"""
        try:
            # 创建红球号码的DataFrame
            red_data = {}
            for i in range(1, 34):
                # 确保球号是两位字符串
                ball = str(i).zfill(2)
                red_data[ball] = []
            
            # 创建蓝球号码的DataFrame
            blue_data = {}
            for i in range(1, 17):
                # 确保球号是两位字符串
                ball = str(i).zfill(2)
                blue_data[ball] = []
            
            # 填充数据
            for _, row in self.data.iterrows():
                # 获取本期红球
                red_balls = []
                for i in range(1, 7):
                    col = f'红球{i}'
                    if col in row:
                        # 确保球号是两位字符串
                        ball = str(int(row[col])).zfill(2)
                        red_balls.append(ball)
                
                # 获取本期蓝球
                if '蓝球' in row:
                    # 确保球号是两位字符串
                    blue_ball = str(int(row['蓝球'])).zfill(2)
                else:
                    blue_ball = None
                
                # 填充红球数据
                for ball in red_data.keys():
                    red_data[ball].append(1 if ball in red_balls else 0)
                
                # 填充蓝球数据
                for ball in blue_data.keys():
                    blue_data[ball].append(1 if ball == blue_ball else 0)
            
            # 创建红球DataFrame
            red_df = pd.DataFrame(red_data)
            
            # 创建蓝球DataFrame
            blue_df = pd.DataFrame(blue_data)
            
            # 计算红球之间的 Jaccard 相似度
            red_correlations = pd.DataFrame(index=red_df.columns, columns=red_df.columns)
            for i, ball_a in enumerate(red_df.columns):
                for j, ball_b in enumerate(red_df.columns):
                    if i == j:
                        red_correlations.loc[ball_a, ball_b] = 1.0
                    elif i < j:
                        a = red_df[ball_a].values
                        b = red_df[ball_b].values
                        intersection = np.sum(a & b)
                        union = np.sum(a | b)
                        jaccard = intersection / union if union > 0 else 0.0
                        red_correlations.loc[ball_a, ball_b] = jaccard
                        red_correlations.loc[ball_b, ball_a] = jaccard
            
            # 计算红球和蓝球之间的 Jaccard 相似度
            red_blue_correlations = pd.DataFrame(index=red_df.columns, columns=blue_df.columns)
            for red_ball in red_df.columns:
                for blue_ball in blue_df.columns:
                    a = red_df[red_ball].values
                    b = blue_df[blue_ball].values
                    intersection = np.sum(a & b)
                    union = np.sum(a | b)
                    jaccard = intersection / union if union > 0 else 0.0
                    red_blue_correlations.loc[red_ball, blue_ball] = jaccard
            
            # 保存相关性数据
            red_corr_file = os.path.join(self.analysis_dir, 'red_ball_correlations.csv')
            red_correlations.to_csv(red_corr_file, encoding='utf-8-sig')
            
            red_blue_corr_file = os.path.join(self.analysis_dir, 'red_blue_correlations.csv')
            red_blue_correlations.to_csv(red_blue_corr_file, encoding='utf-8-sig')
            
            logger.info(f"相关性分析完成，结果已保存至 {red_corr_file} 和 {red_blue_corr_file}")
            
            # 可视化相关性
            self.visualize_correlations(red_correlations, red_blue_correlations)
            
            return red_correlations, red_blue_correlations
        except Exception as e:
            logger.error(f"相关性分析时出错: {e}")
            return None, None
    
    def visualize_correlations(self, red_correlations, red_blue_correlations):
        """可视化相关性分析结果"""
        try:
            # 设置图表风格
            sns.set(style="white")
            
            # 红球相关性热图
            plt.figure(figsize=(16, 14))
            mask = np.triu(np.ones_like(red_correlations, dtype=bool))
            cmap = sns.diverging_palette(230, 20, as_cmap=True)
            
            sns.heatmap(red_correlations, mask=mask, cmap='YlOrRd', vmax=0.3, vmin=0,
                        square=True, linewidths=.5, cbar_kws={"shrink": .5})
            
            plt.title('红球号码相关性热图')
            
            # 保存图表
            red_corr_plot = os.path.join(self.analysis_dir, 'red_correlations.png')
            plt.tight_layout()
            plt.savefig(red_corr_plot)
            plt.close()
            
            # 红蓝球相关性热图
            plt.figure(figsize=(16, 12))
            
            sns.heatmap(red_blue_correlations, cmap='YlOrRd', vmax=0.3, vmin=0,
                        square=True, linewidths=.5, cbar_kws={"shrink": .5})
            
            plt.title('红球与蓝球相关性热图')
            
            # 保存图表
            red_blue_corr_plot = os.path.join(self.analysis_dir, 'red_blue_correlations.png')
            plt.tight_layout()
            plt.savefig(red_blue_corr_plot)
            plt.close()
            
            logger.info(f"相关性可视化完成，图表已保存")
            return True
        except Exception as e:
            logger.error(f"相关性可视化时出错: {e}")
            return False
    
    def generate_analysis_report(self):
        """生成分析报告"""
        try:
            # 加载分析结果
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            red_freq_df = pd.read_csv(red_freq_file)
            
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            blue_freq_df = pd.read_csv(blue_freq_file)
            
            distribution_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            distribution_df = pd.read_csv(distribution_file)
            
            consecutive_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            consecutive_df = pd.read_csv(consecutive_file)
            
            sum_stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            sum_stats_df = pd.read_csv(sum_stats_file)
            
            # 构建分布数据
            distribution_data = {}
            for _, row in distribution_df.iterrows():
                distribution_data[row['特征']] = json.loads(row['值'])
            
            # 构建报告内容
            report_content = f"""# 双色球历史数据分析报告

## 1. 数据概述

- 分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据样本: {len(self.data)}期历史数据
- 分析维度: 频率分析、分布分析、连号分析、和值分析、相关性分析

## 2. 频率分析

### 2.1 红球频率

红球号码出现频率前5名:
"""
            
            # 添加红球频率前5名
            top_red = red_freq_df.sort_values('出现频率', ascending=False).head(5)
            for _, row in top_red.iterrows():
                report_content += f"- {row['红球号码']}: {row['出现次数']}次, 频率{row['出现频率']:.4f}\n"
            
            report_content += "\n红球号码出现频率后5名:\n"
            
            # 添加红球频率后5名
            bottom_red = red_freq_df.sort_values('出现频率').head(5)
            for _, row in bottom_red.iterrows():
                report_content += f"- {row['红球号码']}: {row['出现次数']}次, 频率{row['出现频率']:.4f}\n"
            
            report_content += "\n### 2.2 蓝球频率\n\n蓝球号码出现频率前5名:\n"
            
            # 添加蓝球频率前5名
            top_blue = blue_freq_df.sort_values('出现频率', ascending=False).head(5)
            for _, row in top_blue.iterrows():
                report_content += f"- {row['蓝球号码']}: {row['出现次数']}次, 频率{row['出现频率']:.4f}\n"
            
            report_content += "\n蓝球号码出现频率后5名:\n"
            
            # 添加蓝球频率后5名
            bottom_blue = blue_freq_df.sort_values('出现频率').head(5)
            for _, row in bottom_blue.iterrows():
                report_content += f"- {row['蓝球号码']}: {row['出现次数']}次, 频率{row['出现频率']:.4f}\n"
            
            report_content += f"""
## 3. 分布分析

### 3.1 红球区间分布

- 小区(1-11): {distribution_data['red_zone_counts']['small']}次, 占比{distribution_data['red_zone_ratio']['small']:.2%}
- 中区(12-22): {distribution_data['red_zone_counts']['middle']}次, 占比{distribution_data['red_zone_ratio']['middle']:.2%}
- 大区(23-33): {distribution_data['red_zone_counts']['large']}次, 占比{distribution_data['red_zone_ratio']['large']:.2%}

### 3.2 红球奇偶分布

- 奇数: {distribution_data['red_parity_counts']['odd']}次, 占比{distribution_data['red_parity_ratio']['odd']:.2%}
- 偶数: {distribution_data['red_parity_counts']['even']}次, 占比{distribution_data['red_parity_ratio']['even']:.2%}

### 3.3 蓝球区间分布

- 前区(1-8): {distribution_data['blue_zone_counts']['front']}次, 占比{distribution_data['blue_zone_ratio']['front']:.2%}
- 后区(9-16): {distribution_data['blue_zone_counts']['back']}次, 占比{distribution_data['blue_zone_ratio']['back']:.2%}

### 3.4 蓝球奇偶分布

- 奇数: {distribution_data['blue_parity_counts']['odd']}次, 占比{distribution_data['blue_parity_ratio']['odd']:.2%}
- 偶数: {distribution_data['blue_parity_counts']['even']}次, 占比{distribution_data['blue_parity_ratio']['even']:.2%}

## 4. 连号分析

红球连号情况统计:
"""
            
            # 添加连号统计
            for _, row in consecutive_df.iterrows():
                report_content += f"- {int(row['连号数量'])}个连号: {int(row['出现次数'])}次, 占比{row['出现比例']:.2%}\n"
            
            # 获取和值统计
            sum_min = sum_stats_df[sum_stats_df['统计量'] == '最小值']['值'].values[0]
            sum_max = sum_stats_df[sum_stats_df['统计量'] == '最大值']['值'].values[0]
            sum_mean = sum_stats_df[sum_stats_df['统计量'] == '平均值']['值'].values[0]
            sum_median = sum_stats_df[sum_stats_df['统计量'] == '中位数']['值'].values[0]
            sum_std = sum_stats_df[sum_stats_df['统计量'] == '标准差']['值'].values[0]
            
            report_content += f"""
## 5. 和值分析

红球和值统计:
- 最小值: {int(sum_min)}
- 最大值: {int(sum_max)}
- 平均值: {sum_mean:.2f}
- 中位数: {sum_median:.2f}
- 标准差: {sum_std:.2f}

## 6. 相关性分析

红球号码之间存在一定的相关性，部分号码对之间呈现正相关或负相关关系。详细相关性矩阵请参考相关性热图。

红球与蓝球之间的相关性较弱，但仍有部分组合呈现微弱的正相关或负相关关系。

## 7. 结论与建议

1. 红球号码分布较为均匀，但仍有部分号码出现频率明显高于或低于平均水平。
2. 红球区间分布中，中区号码略占优势，小区次之，大区最少。
3. 红球奇偶比例中，奇数略多于偶数，比例约为{distribution_data['red_parity_ratio']['odd']:.2f}:{distribution_data['red_parity_ratio']['even']:.2f}。
4. 蓝球号码中，前区(1-8)与后区(9-16)出现比例接近，分别为{distribution_data['blue_zone_ratio']['front']:.2%}和{distribution_data['blue_zone_ratio']['back']:.2%}。
5. 蓝球奇偶比例也较为均衡，奇数占比{distribution_data['blue_parity_ratio']['odd']:.2%}，偶数占比{distribution_data['blue_parity_ratio']['even']:.2%}。
6. 红球连号情况中，1个连号出现概率最高，为{consecutive_df.iloc[1]['出现比例']:.2%}，其次是0个连号，为{consecutive_df.iloc[0]['出现比例']:.2%}。
7. 红球和值范围为{int(sum_min)}-{int(sum_max)}，平均值为{sum_mean:.2f}，标准差为{sum_std:.2f}。

建议:
1. 选择红球时，可适当考虑历史高频号码，但不宜过度集中。
2. 红球组合中，建议包含1-2个连号，符合历史分布特征。
3. 红球和值建议控制在{sum_mean-sum_std:.0f}-{sum_mean+sum_std:.0f}之间，接近历史平均水平。
4. 红球奇偶比例建议接近3:3或4:2，符合历史分布特征。
5. 蓝球选择可相对均衡考虑前后区和奇偶性，结合历史频率适当调整。
"""
            
            # 保存报告
            report_file = os.path.join(self.analysis_dir, 'analysis_report.md')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            logger.info(f"分析报告已生成: {report_file}")
            return True
        except Exception as e:
            logger.error(f"生成分析报告时出错: {e}")
            return False
    
    def run_analysis(self):
        """运行所有分析"""
        if not self.preprocess_data():
            logger.error("数据预处理失败，无法继续分析")
            return False
        
        # 频率分析
        self.analyze_frequency()
        
        # 分布分析
        self.analyze_distribution()
        
        # 连号分析
        self.analyze_consecutive_numbers()
        
        # 和值分析
        self.analyze_sum_statistics()
        
        # 相关性分析
        self.analyze_correlations()
        
        # 生成分析报告
        self.generate_analysis_report()
        
        return True

if __name__ == "__main__":
    analyzer = ShuangseqiuAnalyzer()
    analyzer.run_analysis()
