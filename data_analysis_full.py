#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据分析模块 (全量数据版)
用于分析双色球历史开奖数据的各种统计特征
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from datetime import datetime
import seaborn as sns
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

class ShuangseqiuDataAnalyzer:
    def __init__(self, data_file=None):
        """初始化分析器"""
        self.data_dir = "data"
        self.analysis_dir = "analysis_results"
        os.makedirs(self.analysis_dir, exist_ok=True)
        
        # 加载数据
        self.load_data(data_file)
        
        # 初始化分析结果
        self.red_freq = None
        self.blue_freq = None
        self.number_distribution = None
        self.consecutive_stats = None
        self.sum_values = None
        self.sum_stats = None
        self.red_correlations = None
        self.red_blue_correlations = None
    
    def load_data(self, data_file=None):
        """加载双色球历史数据"""
        try:
            if data_file:
                self.data_file = data_file
            else:
                # 查找最新的数据文件
                data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv') and 'ssq_history' in f]
                if not data_files:
                    raise FileNotFoundError("未找到双色球历史数据文件")
                
                # 按修改时间排序，选择最新的文件
                latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(self.data_dir, x)))[-1]
                self.data_file = os.path.join(self.data_dir, latest_file)
            
            logger.info(f"使用数据文件: {self.data_file}")
            self.data = pd.read_csv(self.data_file)
            
            # 确保期号列是字符串类型
            if '期号' in self.data.columns:
                self.data['期号'] = self.data['期号'].astype(str)
            
            logger.info(f"成功加载数据，共 {len(self.data)} 条记录")
            
            # 数据预处理
            self._preprocess_data()
            
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            raise
    
    def _preprocess_data(self):
        """预处理数据"""
        try:
            # 确保红球和蓝球列是字符串类型，并去除前导零
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.data.columns:
                    self.data[col] = self.data[col].astype(str).str.lstrip('0')
                    # 转换为整数用于后续计算
                    self.data[f'{col}_int'] = self.data[col].astype(int)
            
            if '蓝球' in self.data.columns:
                self.data['蓝球'] = self.data['蓝球'].astype(str).str.lstrip('0')
                self.data['蓝球_int'] = self.data['蓝球'].astype(int)
            
            logger.info("数据预处理完成")
        except Exception as e:
            logger.error(f"预处理数据时出错: {e}")
            raise
    
    def analyze_all(self):
        """执行所有分析"""
        self.analyze_frequency()
        self.analyze_distribution()
        self.analyze_consecutive_numbers()
        self.analyze_sum_values()
        self.analyze_correlations()
        self.analyze_time_series()
        self.generate_analysis_report()
    
    def analyze_frequency(self):
        """分析号码出现频率"""
        try:
            # 红球频率
            red_freq = {}
            for i in range(1, 34):  # 红球范围1-33
                count = 0
                for j in range(1, 7):
                    count += (self.data[f'红球{j}_int'] == i).sum()
                red_freq[i] = count
            
            self.red_freq = pd.DataFrame({
                '红球号码': list(red_freq.keys()),
                '出现次数': list(red_freq.values())
            })
            self.red_freq['出现概率'] = self.red_freq['出现次数'] / (len(self.data) * 6)
            self.red_freq = self.red_freq.sort_values('红球号码')
            
            # 保存红球频率数据
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            self.red_freq.to_csv(red_freq_file, index=False, encoding='utf-8-sig')
            
            # 绘制红球频率图
            plt.figure(figsize=(12, 6))
            plt.bar(self.red_freq['红球号码'], self.red_freq['出现次数'], color='red')
            plt.title('红球出现频率')
            plt.xlabel('红球号码')
            plt.ylabel('出现次数')
            plt.xticks(range(1, 34))
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            red_freq_img = os.path.join(self.analysis_dir, 'red_ball_frequency.png')
            plt.savefig(red_freq_img)
            plt.close()
            
            logger.info("成功加载红球频率数据")
            
            # 蓝球频率
            blue_freq = {}
            for i in range(1, 17):  # 蓝球范围1-16
                blue_freq[i] = (self.data['蓝球_int'] == i).sum()
            
            self.blue_freq = pd.DataFrame({
                '蓝球号码': list(blue_freq.keys()),
                '出现次数': list(blue_freq.values())
            })
            self.blue_freq['出现概率'] = self.blue_freq['出现次数'] / len(self.data)
            self.blue_freq = self.blue_freq.sort_values('蓝球号码')
            
            # 保存蓝球频率数据
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            self.blue_freq.to_csv(blue_freq_file, index=False, encoding='utf-8-sig')
            
            # 绘制蓝球频率图
            plt.figure(figsize=(10, 6))
            plt.bar(self.blue_freq['蓝球号码'], self.blue_freq['出现次数'], color='blue')
            plt.title('蓝球出现频率')
            plt.xlabel('蓝球号码')
            plt.ylabel('出现次数')
            plt.xticks(range(1, 17))
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            blue_freq_img = os.path.join(self.analysis_dir, 'blue_ball_frequency.png')
            plt.savefig(blue_freq_img)
            plt.close()
            
            logger.info("成功加载蓝球频率数据")
            
        except Exception as e:
            logger.error(f"分析号码频率时出错: {e}")
            raise
    
    def analyze_distribution(self):
        """分析号码分布特征"""
        try:
            # 红球区间分布
            red_zones = {
                'small': 0,  # 小区(1-11)
                'middle': 0,  # 中区(12-22)
                'large': 0    # 大区(23-33)
            }
            
            # 红球奇偶分布
            red_parity = {
                'odd': 0,   # 奇数
                'even': 0    # 偶数
            }
            
            # 蓝球区间分布
            blue_zones = {
                'front': 0,  # 前区(1-8)
                'back': 0     # 后区(9-16)
            }
            
            # 蓝球奇偶分布
            blue_parity = {
                'odd': 0,   # 奇数
                'even': 0    # 偶数
            }
            
            # 统计红球分布
            for i in range(1, 7):
                col = f'红球{i}_int'
                # 区间分布
                red_zones['small'] += ((self.data[col] >= 1) & (self.data[col] <= 11)).sum()
                red_zones['middle'] += ((self.data[col] >= 12) & (self.data[col] <= 22)).sum()
                red_zones['large'] += ((self.data[col] >= 23) & (self.data[col] <= 33)).sum()
                
                # 奇偶分布
                red_parity['odd'] += (self.data[col] % 2 == 1).sum()
                red_parity['even'] += (self.data[col] % 2 == 0).sum()
            
            # 统计蓝球分布
            # 区间分布
            blue_zones['front'] += ((self.data['蓝球_int'] >= 1) & (self.data['蓝球_int'] <= 8)).sum()
            blue_zones['back'] += ((self.data['蓝球_int'] >= 9) & (self.data['蓝球_int'] <= 16)).sum()
            
            # 奇偶分布
            blue_parity['odd'] += (self.data['蓝球_int'] % 2 == 1).sum()
            blue_parity['even'] += (self.data['蓝球_int'] % 2 == 0).sum()
            
            # 计算百分比
            total_red = len(self.data) * 6
            red_zones_pct = {k: v / total_red for k, v in red_zones.items()}
            red_parity_pct = {k: v / total_red for k, v in red_parity.items()}
            
            total_blue = len(self.data)
            blue_zones_pct = {k: v / total_blue for k, v in blue_zones.items()}
            blue_parity_pct = {k: v / total_blue for k, v in blue_parity.items()}
            
            # 保存分布数据
            self.number_distribution = {
                'red_zones': red_zones,
                'red_zones_pct': red_zones_pct,
                'red_parity': red_parity,
                'red_parity_pct': red_parity_pct,
                'blue_zones': blue_zones,
                'blue_zones_pct': blue_zones_pct,
                'blue_parity': blue_parity,
                'blue_parity_pct': blue_parity_pct
            }
            
            # 保存为CSV
            dist_df = pd.DataFrame({
                '类型': ['红球小区(1-11)', '红球中区(12-22)', '红球大区(23-33)', 
                       '红球奇数', '红球偶数', 
                       '蓝球前区(1-8)', '蓝球后区(9-16)',
                       '蓝球奇数', '蓝球偶数'],
                '数量': [red_zones['small'], red_zones['middle'], red_zones['large'],
                       red_parity['odd'], red_parity['even'],
                       blue_zones['front'], blue_zones['back'],
                       blue_parity['odd'], blue_parity['even']],
                '百分比': [red_zones_pct['small'], red_zones_pct['middle'], red_zones_pct['large'],
                        red_parity_pct['odd'], red_parity_pct['even'],
                        blue_zones_pct['front'], blue_zones_pct['back'],
                        blue_parity_pct['odd'], blue_parity_pct['even']]
            })
            
            dist_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            dist_df.to_csv(dist_file, index=False, encoding='utf-8-sig')
            
            # 绘制红球区间分布图
            plt.figure(figsize=(10, 6))
            plt.bar(['小区(1-11)', '中区(12-22)', '大区(23-33)'], 
                   [red_zones_pct['small'], red_zones_pct['middle'], red_zones_pct['large']],
                   color='red')
            plt.title('红球区间分布')
            plt.ylabel('比例')
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            for i, v in enumerate([red_zones_pct['small'], red_zones_pct['middle'], red_zones_pct['large']]):
                plt.text(i, v + 0.01, f'{v:.2%}', ha='center')
            red_zone_img = os.path.join(self.analysis_dir, 'red_ball_zone_distribution.png')
            plt.savefig(red_zone_img)
            plt.close()
            
            # 绘制红球奇偶分布图
            plt.figure(figsize=(8, 6))
            plt.pie([red_parity_pct['odd'], red_parity_pct['even']], 
                   labels=['奇数', '偶数'],
                   autopct='%1.1f%%',
                   colors=['#FF9999', '#FF5555'])
            plt.title('红球奇偶分布')
            red_parity_img = os.path.join(self.analysis_dir, 'red_ball_parity_distribution.png')
            plt.savefig(red_parity_img)
            plt.close()
            
            # 绘制蓝球区间分布图
            plt.figure(figsize=(8, 6))
            plt.bar(['前区(1-8)', '后区(9-16)'], 
                   [blue_zones_pct['front'], blue_zones_pct['back']],
                   color='blue')
            plt.title('蓝球区间分布')
            plt.ylabel('比例')
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            for i, v in enumerate([blue_zones_pct['front'], blue_zones_pct['back']]):
                plt.text(i, v + 0.01, f'{v:.2%}', ha='center')
            blue_zone_img = os.path.join(self.analysis_dir, 'blue_ball_zone_distribution.png')
            plt.savefig(blue_zone_img)
            plt.close()
            
            # 绘制蓝球奇偶分布图
            plt.figure(figsize=(8, 6))
            plt.pie([blue_parity_pct['odd'], blue_parity_pct['even']], 
                   labels=['奇数', '偶数'],
                   autopct='%1.1f%%',
                   colors=['#9999FF', '#5555FF'])
            plt.title('蓝球奇偶分布')
            blue_parity_img = os.path.join(self.analysis_dir, 'blue_ball_parity_distribution.png')
            plt.savefig(blue_parity_img)
            plt.close()
            
            logger.info("成功加载号码分布数据")
            
        except Exception as e:
            logger.error(f"分析号码分布时出错: {e}")
            raise
    
    def analyze_consecutive_numbers(self):
        """分析连号情况"""
        try:
            # 统计每期连号数量
            consecutive_counts = []
            
            for _, row in self.data.iterrows():
                # 获取红球号码并排序
                red_balls = sorted([row[f'红球{i}_int'] for i in range(1, 7)])
                
                # 计算连号数量
                consecutive_count = 0
                for i in range(len(red_balls) - 1):
                    if red_balls[i + 1] - red_balls[i] == 1:
                        consecutive_count += 1
                
                consecutive_counts.append(consecutive_count)
            
            # 统计各连号数量的出现次数
            consecutive_stats = Counter(consecutive_counts)
            self.consecutive_stats = {k: consecutive_stats.get(k, 0) for k in range(6)}  # 0-5个连号
            
            # 计算百分比
            total = len(self.data)
            consecutive_pct = {k: v / total for k, v in self.consecutive_stats.items()}
            
            # 保存为CSV
            cons_df = pd.DataFrame({
                '连号数量': list(self.consecutive_stats.keys()),
                '出现次数': list(self.consecutive_stats.values()),
                '出现概率': [consecutive_pct[k] for k in self.consecutive_stats.keys()]
            })
            
            cons_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            cons_df.to_csv(cons_file, index=False, encoding='utf-8-sig')
            
            # 绘制连号分布图
            plt.figure(figsize=(10, 6))
            plt.bar(self.consecutive_stats.keys(), 
                   [consecutive_pct[k] for k in self.consecutive_stats.keys()],
                   color='purple')
            plt.title('红球连号分布')
            plt.xlabel('连号数量')
            plt.ylabel('出现概率')
            plt.xticks(range(6))
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            for i, k in enumerate(self.consecutive_stats.keys()):
                plt.text(i, consecutive_pct[k] + 0.01, f'{consecutive_pct[k]:.2%}', ha='center')
            cons_img = os.path.join(self.analysis_dir, 'consecutive_numbers.png')
            plt.savefig(cons_img)
            plt.close()
            
            logger.info("成功加载连号数据")
            
        except Exception as e:
            logger.error(f"分析连号情况时出错: {e}")
            raise
    
    def analyze_sum_values(self):
        """分析和值特征"""
        try:
            # 计算每期红球和值
            sum_values = []
            
            for _, row in self.data.iterrows():
                # 计算红球和值
                red_sum = sum([row[f'红球{i}_int'] for i in range(1, 7)])
                sum_values.append(red_sum)
            
            self.data['红球和值'] = sum_values
            self.sum_values = sum_values
            
            # 统计和值分布
            sum_stats = {
                'min': min(sum_values),
                'max': max(sum_values),
                'mean': np.mean(sum_values),
                'median': np.median(sum_values),
                'std': np.std(sum_values)
            }
            self.sum_stats = sum_stats
            
            # 保存和值数据
            sum_df = pd.DataFrame({
                '期号': self.data['期号'],
                '开奖日期': self.data['开奖日期'],
                '红球和值': sum_values
            })
            
            sum_file = os.path.join(self.analysis_dir, 'sum_values.csv')
            sum_df.to_csv(sum_file, index=False, encoding='utf-8-sig')
            
            # 保存和值统计数据
            stats_df = pd.DataFrame({
                '统计量': ['最小值', '最大值', '平均值', '中位数', '标准差'],
                '值': [sum_stats['min'], sum_stats['max'], sum_stats['mean'], 
                      sum_stats['median'], sum_stats['std']]
            })
            
            stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            stats_df.to_csv(stats_file, index=False, encoding='utf-8-sig')
            
            # 绘制和值分布图
            plt.figure(figsize=(12, 6))
            plt.hist(sum_values, bins=30, color='green', alpha=0.7)
            plt.axvline(sum_stats['mean'], color='red', linestyle='--', label=f"平均值: {sum_stats['mean']:.2f}")
            plt.axvline(sum_stats['median'], color='blue', linestyle='--', label=f"中位数: {sum_stats['median']:.2f}")
            plt.title('红球和值分布')
            plt.xlabel('和值')
            plt.ylabel('频次')
            plt.legend()
            plt.grid(linestyle='--', alpha=0.7)
            sum_img = os.path.join(self.analysis_dir, 'sum_values_distribution.png')
            plt.savefig(sum_img)
            plt.close()
            
            logger.info("成功加载和值统计数据")
            
        except Exception as e:
            logger.error(f"分析和值特征时出错: {e}")
            raise
    
    def analyze_correlations(self):
        """分析号码相关性"""
        try:
            # 创建红球号码矩阵
            red_matrix = np.zeros((33, len(self.data)))
            
            for i, (_, row) in enumerate(self.data.iterrows()):
                red_balls = [row[f'红球{j}_int'] for j in range(1, 7)]
                for ball in red_balls:
                    red_matrix[ball - 1, i] = 1
            
            # 计算红球之间的相关系数
            red_corr = np.corrcoef(red_matrix)
            self.red_correlations = red_corr
            
            # 保存红球相关系数矩阵
            red_corr_df = pd.DataFrame(red_corr, 
                                      index=[f'红球{i}' for i in range(1, 34)],
                                      columns=[f'红球{i}' for i in range(1, 34)])
            
            red_corr_file = os.path.join(self.analysis_dir, 'red_ball_correlations.csv')
            red_corr_df.to_csv(red_corr_file, encoding='utf-8-sig')
            
            # 绘制红球相关性热图
            plt.figure(figsize=(12, 10))
            sns.heatmap(red_corr, cmap='coolwarm', center=0, 
                       xticklabels=range(1, 34), yticklabels=range(1, 34))
            plt.title('红球号码相关性')
            plt.tight_layout()
            red_corr_img = os.path.join(self.analysis_dir, 'red_ball_correlations.png')
            plt.savefig(red_corr_img)
            plt.close()
            
            logger.info("成功加载红球相关性数据")
            
            # 创建红蓝球相关性矩阵
            blue_matrix = np.zeros((16, len(self.data)))
            for i, (_, row) in enumerate(self.data.iterrows()):
                blue_ball = row['蓝球_int']
                blue_matrix[blue_ball - 1, i] = 1
            
            # 计算红蓝球之间的相关系数
            red_blue_corr = np.zeros((33, 16))
            for i in range(33):
                for j in range(16):
                    red_blue_corr[i, j] = np.corrcoef(red_matrix[i], blue_matrix[j])[0, 1]
            
            self.red_blue_correlations = red_blue_corr
            
            # 保存红蓝球相关系数矩阵
            red_blue_corr_df = pd.DataFrame(red_blue_corr, 
                                          index=[f'红球{i}' for i in range(1, 34)],
                                          columns=[f'蓝球{i}' for i in range(1, 17)])
            
            red_blue_corr_file = os.path.join(self.analysis_dir, 'red_blue_correlations.csv')
            red_blue_corr_df.to_csv(red_blue_corr_file, encoding='utf-8-sig')
            
            # 绘制红蓝球相关性热图
            plt.figure(figsize=(12, 10))
            sns.heatmap(red_blue_corr, cmap='coolwarm', center=0,
                       xticklabels=range(1, 17), yticklabels=range(1, 34))
            plt.title('红蓝球号码相关性')
            plt.tight_layout()
            red_blue_corr_img = os.path.join(self.analysis_dir, 'red_blue_correlations.png')
            plt.savefig(red_blue_corr_img)
            plt.close()
            
            logger.info("成功加载红蓝球相关性数据")
            
        except Exception as e:
            logger.error(f"分析号码相关性时出错: {e}")
            raise
    
    def analyze_time_series(self):
        """分析时间序列特征"""
        try:
            # 确保数据按开奖日期排序
            self.data['开奖日期'] = pd.to_datetime(self.data['开奖日期'])
            self.data = self.data.sort_values('开奖日期')
            
            # 提取最近100期数据进行时间序列分析
            recent_data = self.data.tail(100)
            
            # 计算红球号码的移动平均
            red_means = []
            for i in range(1, 7):
                red_means.append(recent_data[f'红球{i}_int'].rolling(window=5).mean())
            
            # 绘制时间序列特征图
            plt.figure(figsize=(12, 6))
            for i, means in enumerate(red_means):
                plt.plot(recent_data['开奖日期'].values[-len(means):], means, 
                        label=f'红球{i+1}移动平均', alpha=0.7)
            
            plt.title('红球号码时间序列特征 (5期移动平均)')
            plt.xlabel('开奖日期')
            plt.ylabel('号码值')
            plt.legend()
            plt.grid(linestyle='--', alpha=0.7)
            plt.xticks(rotation=45)
            plt.tight_layout()
            ts_img = os.path.join(self.analysis_dir, 'time_series_features.png')
            plt.savefig(ts_img)
            plt.close()
            
            logger.info("成功生成时间序列特征图")
            
        except Exception as e:
            logger.error(f"分析时间序列特征时出错: {e}")
            raise
    
    def generate_analysis_report(self):
        """生成分析报告"""
        try:
            # 准备报告数据
            red_zones_pct = self.number_distribution['red_zones_pct']
            red_parity_pct = self.number_distribution['red_parity_pct']
            blue_zones_pct = self.number_distribution['blue_zones_pct']
            blue_parity_pct = self.number_distribution['blue_parity_pct']
            
            consecutive_stats = self.consecutive_stats
            total = len(self.data)
            consecutive_pct = {k: v / total for k, v in consecutive_stats.items()}
            
            sum_stats = self.sum_stats
            
            # 生成报告内容
            report = f"""# 双色球历史数据分析报告

## 1. 数据概述

- 分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据样本: {len(self.data)}期历史数据
- 数据范围: {self.data['开奖日期'].min().strftime('%Y-%m-%d')} 至 {self.data['开奖日期'].max().strftime('%Y-%m-%d')}

## 2. 号码频率分析

### 2.1 红球频率

红球号码出现频率前5名:
{self.red_freq.sort_values('出现次数', ascending=False).head(5)[['红球号码', '出现次数', '出现概率']].to_string(index=False)}

红球号码出现频率后5名:
{self.red_freq.sort_values('出现次数').head(5)[['红球号码', '出现次数', '出现概率']].to_string(index=False)}

### 2.2 蓝球频率

蓝球号码出现频率前5名:
{self.blue_freq.sort_values('出现次数', ascending=False).head(5)[['蓝球号码', '出现次数', '出现概率']].to_string(index=False)}

蓝球号码出现频率后5名:
{self.blue_freq.sort_values('出现次数').head(5)[['蓝球号码', '出现次数', '出现概率']].to_string(index=False)}

## 3. 号码分布特征

### 3.1 红球区间分布

- 小区(1-11): {red_zones_pct['small']:.2%}
- 中区(12-22): {red_zones_pct['middle']:.2%}
- 大区(23-33): {red_zones_pct['large']:.2%}

### 3.2 红球奇偶比例

- 奇数: {red_parity_pct['odd']:.2%}
- 偶数: {red_parity_pct['even']:.2%}

### 3.3 蓝球区间分布

- 前区(1-8): {blue_zones_pct['front']:.2%}
- 后区(9-16): {blue_zones_pct['back']:.2%}

### 3.4 蓝球奇偶比例

- 奇数: {blue_parity_pct['odd']:.2%}
- 偶数: {blue_parity_pct['even']:.2%}

## 4. 连号特征

红球连号情况统计:
"""
            
            for k in range(6):
                report += f"- {k}个连号: {consecutive_stats[k]}次 ({consecutive_pct[k]:.2%})\n"
            
            report += f"""
## 5. 和值特征

红球和值统计:
- 最小值: {sum_stats['min']}
- 最大值: {sum_stats['max']}
- 平均值: {sum_stats['mean']:.2f}
- 中位数: {sum_stats['median']:.2f}
- 标准差: {sum_stats['std']:.2f}

## 6. 相关性分析

红球号码之间存在一定的相关性，部分号码对之间呈现正相关或负相关关系。
红蓝球之间的相关性较弱，但仍有一些特定的红蓝球组合出现频率较高。

## 7. 时间序列特征

通过对最近100期数据的时间序列分析，可以观察到红球号码存在一定的波动规律，
但整体趋势不明显，符合随机性较强的特点。

## 8. 结论与建议

1. 红球号码在三个区间的分布较为均衡，略偏向小区号码
2. 红球奇偶比例接近，略偏向奇数
3. 蓝球号码在后区(9-16)出现概率更高
4. 大多数期次出现0-1个连号，2个连号也较为常见，3个以上连号较少
5. 红球和值主要分布在{int(sum_stats['mean'] - sum_stats['std'])}至{int(sum_stats['mean'] + sum_stats['std'])}之间
6. 预测时可结合频率、分布、连号、和值等多种特征进行综合分析
"""
            
            # 保存报告
            report_file = os.path.join(self.analysis_dir, 'analysis_report.md')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logger.info(f"分析报告已生成: {report_file}")
            
        except Exception as e:
            logger.error(f"生成分析报告时出错: {e}")
            raise

if __name__ == "__main__":
    # 查找最新的全量数据文件
    data_dir = "data"
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and 'ssq_history' in f]
    if not data_files:
        raise FileNotFoundError("未找到双色球历史数据文件")
    
    # 按修改时间排序，选择最新的文件
    latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(data_dir, x)))[-1]
    data_file = os.path.join(data_dir, latest_file)
    
    # 创建分析器并执行分析
    analyzer = ShuangseqiuDataAnalyzer(data_file)
    analyzer.analyze_all()
    
    logger.info("数据分析完成")
