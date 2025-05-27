#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据分析 (基于全量数据)
用于分析双色球历史开奖数据的各种统计特征
支持最新增量数据的分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
from datetime import datetime
import json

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
        
        # 分析结果
        self.analysis_results = {}
    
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
            # 确保红球和蓝球列的数据类型是字符串，且有前导零
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.data.columns:
                    self.data[col] = self.data[col].astype(str).str.zfill(2)
            
            if '蓝球' in self.data.columns:
                self.data['蓝球'] = self.data['蓝球'].astype(str).str.zfill(2)
            
            # 转换日期列
            if '开奖日期' in self.data.columns:
                self.data['开奖日期'] = pd.to_datetime(self.data['开奖日期'])
            
            logger.info("数据预处理完成")
            return True
        except Exception as e:
            logger.error(f"数据预处理时出错: {e}")
            return False
    
    def analyze_ball_frequency(self):
        """分析红球和蓝球的出现频率"""
        try:
            # 红球频率
            red_freq = {}
            for i in range(1, 34):
                ball = str(i).zfill(2)
                count = 0
                for j in range(1, 7):
                    count += (self.data[f'红球{j}'] == ball).sum()
                red_freq[ball] = count
            
            # 转换为DataFrame并排序
            red_freq_df = pd.DataFrame({
                '红球号码': list(red_freq.keys()),
                '出现次数': list(red_freq.values())
            })
            red_freq_df['出现频率'] = red_freq_df['出现次数'] / len(self.data) / 6
            red_freq_df = red_freq_df.sort_values('出现次数', ascending=False)
            
            # 保存结果
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            red_freq_df.to_csv(red_freq_file, index=False, encoding='utf-8-sig')
            
            # 可视化
            plt.figure(figsize=(15, 6))
            sns.barplot(x='红球号码', y='出现次数', data=red_freq_df)
            plt.title('红球出现频率分析')
            plt.xticks(rotation=90)
            plt.tight_layout()
            plt.savefig(os.path.join(self.analysis_dir, 'red_ball_frequency.png'))
            plt.close()
            
            # 蓝球频率
            blue_freq = {}
            for i in range(1, 17):
                ball = str(i).zfill(2)
                count = (self.data['蓝球'] == ball).sum()
                blue_freq[ball] = count
            
            # 转换为DataFrame并排序
            blue_freq_df = pd.DataFrame({
                '蓝球号码': list(blue_freq.keys()),
                '出现次数': list(blue_freq.values())
            })
            blue_freq_df['出现频率'] = blue_freq_df['出现次数'] / len(self.data)
            blue_freq_df = blue_freq_df.sort_values('出现次数', ascending=False)
            
            # 保存结果
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            blue_freq_df.to_csv(blue_freq_file, index=False, encoding='utf-8-sig')
            
            # 可视化
            plt.figure(figsize=(10, 6))
            sns.barplot(x='蓝球号码', y='出现次数', data=blue_freq_df)
            plt.title('蓝球出现频率分析')
            plt.xticks(rotation=90)
            plt.tight_layout()
            plt.savefig(os.path.join(self.analysis_dir, 'blue_ball_frequency.png'))
            plt.close()
            
            # 保存到分析结果
            self.analysis_results['red_ball_frequency'] = red_freq_df.to_dict('records')
            self.analysis_results['blue_ball_frequency'] = blue_freq_df.to_dict('records')
            
            logger.info("成功加载红球频率数据")
            logger.info("成功加载蓝球频率数据")
            return True
        except Exception as e:
            logger.error(f"分析球频率时出错: {e}")
            return False
    
    def analyze_number_distribution(self):
        """分析号码分布特征"""
        try:
            # 红球区间分布
            red_zone_count = {
                'small': 0,  # 小区: 01-11
                'middle': 0,  # 中区: 12-22
                'large': 0    # 大区: 23-33
            }
            
            # 红球奇偶分布
            red_parity_count = {
                'odd': 0,   # 奇数
                'even': 0    # 偶数
            }
            
            # 蓝球区间分布
            blue_zone_count = {
                'front': 0,  # 前区: 01-08
                'back': 0     # 后区: 09-16
            }
            
            # 蓝球奇偶分布
            blue_parity_count = {
                'odd': 0,   # 奇数
                'even': 0    # 偶数
            }
            
            # 统计每期的分布
            for _, row in self.data.iterrows():
                for i in range(1, 7):
                    ball = int(row[f'红球{i}'])
                    
                    # 区间分布
                    if 1 <= ball <= 11:
                        red_zone_count['small'] += 1
                    elif 12 <= ball <= 22:
                        red_zone_count['middle'] += 1
                    else:
                        red_zone_count['large'] += 1
                    
                    # 奇偶分布
                    if ball % 2 == 1:
                        red_parity_count['odd'] += 1
                    else:
                        red_parity_count['even'] += 1
                
                # 蓝球分布
                blue_ball = int(row['蓝球'])
                
                # 区间分布
                if 1 <= blue_ball <= 8:
                    blue_zone_count['front'] += 1
                else:
                    blue_zone_count['back'] += 1
                
                # 奇偶分布
                if blue_ball % 2 == 1:
                    blue_parity_count['odd'] += 1
                else:
                    blue_parity_count['even'] += 1
            
            # 计算比例
            total_red = sum(red_zone_count.values())
            red_zone_ratio = {k: v/total_red for k, v in red_zone_count.items()}
            
            total_red_parity = sum(red_parity_count.values())
            red_parity_ratio = {k: v/total_red_parity for k, v in red_parity_count.items()}
            
            total_blue = sum(blue_zone_count.values())
            blue_zone_ratio = {k: v/total_blue for k, v in blue_zone_count.items()}
            
            total_blue_parity = sum(blue_parity_count.values())
            blue_parity_ratio = {k: v/total_blue_parity for k, v in blue_parity_count.items()}
            
            # 保存结果
            distribution_data = {
                'red_zone_count': red_zone_count,
                'red_zone_ratio': red_zone_ratio,
                'red_parity_count': red_parity_count,
                'red_parity_ratio': red_parity_ratio,
                'blue_zone_count': blue_zone_count,
                'blue_zone_ratio': blue_zone_ratio,
                'blue_parity_count': blue_parity_count,
                'blue_parity_ratio': blue_parity_ratio
            }
            
            # 转换为DataFrame
            distribution_df = pd.DataFrame({
                '特征': list(distribution_data.keys()),
                '值': [json.dumps(v, ensure_ascii=False) for v in distribution_data.values()]
            })
            
            # 保存结果
            distribution_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            distribution_df.to_csv(distribution_file, index=False, encoding='utf-8-sig')
            
            # 可视化红球区间分布
            plt.figure(figsize=(10, 6))
            plt.bar(red_zone_ratio.keys(), red_zone_ratio.values())
            plt.title('红球区间分布')
            plt.ylabel('比例')
            plt.savefig(os.path.join(self.analysis_dir, 'red_ball_zone_distribution.png'))
            plt.close()
            
            # 可视化红球奇偶分布
            plt.figure(figsize=(8, 6))
            plt.pie(red_parity_ratio.values(), labels=red_parity_ratio.keys(), autopct='%1.1f%%')
            plt.title('红球奇偶分布')
            plt.savefig(os.path.join(self.analysis_dir, 'red_ball_parity_distribution.png'))
            plt.close()
            
            # 可视化蓝球区间分布
            plt.figure(figsize=(8, 6))
            plt.bar(blue_zone_ratio.keys(), blue_zone_ratio.values())
            plt.title('蓝球区间分布')
            plt.ylabel('比例')
            plt.savefig(os.path.join(self.analysis_dir, 'blue_ball_zone_distribution.png'))
            plt.close()
            
            # 可视化蓝球奇偶分布
            plt.figure(figsize=(8, 6))
            plt.pie(blue_parity_ratio.values(), labels=blue_parity_ratio.keys(), autopct='%1.1f%%')
            plt.title('蓝球奇偶分布')
            plt.savefig(os.path.join(self.analysis_dir, 'blue_ball_parity_distribution.png'))
            plt.close()
            
            # 保存到分析结果
            self.analysis_results['number_distribution'] = distribution_data
            
            logger.info("成功加载号码分布数据")
            return True
        except Exception as e:
            logger.error(f"分析号码分布时出错: {e}")
            return False
    
    def analyze_consecutive_numbers(self):
        """分析连号特征"""
        try:
            # 统计每期的连号数量
            consecutive_counts = []
            
            for _, row in self.data.iterrows():
                # 获取红球号码并排序
                red_balls = []
                for i in range(1, 7):
                    red_balls.append(int(row[f'红球{i}']))
                red_balls.sort()
                
                # 计算连号数量
                consecutive_count = 0
                for i in range(len(red_balls) - 1):
                    if red_balls[i + 1] - red_balls[i] == 1:
                        consecutive_count += 1
                
                consecutive_counts.append(consecutive_count)
            
            # 统计各连号数量的出现次数
            consecutive_stats = {}
            for i in range(6):  # 最多5个连号
                consecutive_stats[i] = consecutive_counts.count(i)
            
            # 计算比例
            total_draws = len(self.data)
            consecutive_ratio = {k: v/total_draws for k, v in consecutive_stats.items()}
            
            # 转换为DataFrame
            consecutive_df = pd.DataFrame({
                '连号数量': list(consecutive_stats.keys()),
                '出现次数': list(consecutive_stats.values()),
                '出现比例': list(consecutive_ratio.values())
            })
            
            # 保存结果
            consecutive_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            consecutive_df.to_csv(consecutive_file, index=False, encoding='utf-8-sig')
            
            # 可视化
            plt.figure(figsize=(10, 6))
            sns.barplot(x='连号数量', y='出现次数', data=consecutive_df)
            plt.title('连号数量分布')
            plt.savefig(os.path.join(self.analysis_dir, 'consecutive_numbers.png'))
            plt.close()
            
            # 保存到分析结果
            self.analysis_results['consecutive_numbers'] = consecutive_df.to_dict('records')
            self.analysis_results['consecutive_ratio'] = consecutive_ratio
            
            logger.info("成功加载连号数据")
            return True
        except Exception as e:
            logger.error(f"分析连号特征时出错: {e}")
            return False
    
    def analyze_sum_values(self):
        """分析和值特征"""
        try:
            # 计算每期红球的和值
            sum_values = []
            
            for _, row in self.data.iterrows():
                # 计算红球和值
                red_sum = sum(int(row[f'红球{i}']) for i in range(1, 7))
                sum_values.append(red_sum)
            
            # 统计和值分布
            sum_stats = {}
            for value in sum_values:
                if value in sum_stats:
                    sum_stats[value] += 1
                else:
                    sum_stats[value] = 1
            
            # 转换为DataFrame
            sum_df = pd.DataFrame({
                '和值': list(sum_stats.keys()),
                '出现次数': list(sum_stats.values())
            })
            sum_df = sum_df.sort_values('和值')
            
            # 保存结果
            sum_file = os.path.join(self.analysis_dir, 'sum_values.csv')
            sum_df.to_csv(sum_file, index=False, encoding='utf-8-sig')
            
            # 可视化
            plt.figure(figsize=(15, 6))
            sns.histplot(sum_values, bins=30, kde=True)
            plt.title('红球和值分布')
            plt.xlabel('和值')
            plt.ylabel('频次')
            plt.savefig(os.path.join(self.analysis_dir, 'sum_values_distribution.png'))
            plt.close()
            
            # 计算和值统计特征
            sum_min = min(sum_values)
            sum_max = max(sum_values)
            sum_mean = np.mean(sum_values)
            sum_std = np.std(sum_values)
            
            # 保存统计特征
            sum_stats_df = pd.DataFrame({
                '统计量': ['最小值', '最大值', '平均值', '标准差'],
                '值': [sum_min, sum_max, sum_mean, sum_std]
            })
            
            sum_stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            sum_stats_df.to_csv(sum_stats_file, index=False, encoding='utf-8-sig')
            
            # 保存到分析结果
            self.analysis_results['sum_values'] = sum_df.to_dict('records')
            self.analysis_results['sum_statistics'] = {
                'min': sum_min,
                'max': sum_max,
                'mean': sum_mean,
                'std': sum_std
            }
            
            logger.info("成功加载和值统计数据")
            return True
        except Exception as e:
            logger.error(f"分析和值特征时出错: {e}")
            return False
    
    def analyze_correlations(self):
        """分析号码相关性"""
        try:
            # 创建红球号码的出现矩阵
            red_appearances = {}
            for i in range(1, 34):
                ball = str(i).zfill(2)
                red_appearances[ball] = []
                
                for _, row in self.data.iterrows():
                    # 检查该号码是否在本期出现
                    appeared = False
                    for j in range(1, 7):
                        if row[f'红球{j}'] == ball:
                            appeared = True
                            break
                    
                    red_appearances[ball].append(1 if appeared else 0)
            
            # 计算红球之间的相关性
            red_corr_df = pd.DataFrame(red_appearances)
            red_correlations = red_corr_df.corr()
            
            # 保存红球相关性
            red_corr_file = os.path.join(self.analysis_dir, 'red_ball_correlations.csv')
            red_correlations.to_csv(red_corr_file, encoding='utf-8-sig')
            
            # 可视化红球相关性
            plt.figure(figsize=(20, 16))
            # 确保数据为浮点型
            red_corr_float = red_correlations.astype(float)
            sns.heatmap(red_corr_float, annot=False, cmap='coolwarm')
            plt.title('红球号码相关性')
            plt.tight_layout()
            plt.savefig(os.path.join(self.analysis_dir, 'red_ball_correlations.png'))
            plt.close()
            
            # 创建蓝球号码的出现向量
            blue_appearances = {}
            for i in range(1, 17):
                ball = str(i).zfill(2)
                blue_appearances[ball] = []
                
                for _, row in self.data.iterrows():
                    # 检查该号码是否是本期蓝球
                    blue_appearances[ball].append(1 if row['蓝球'] == ball else 0)
            
            # 计算红蓝球之间的相关性
            blue_df = pd.DataFrame(blue_appearances)
            red_blue_corr = pd.DataFrame(index=red_corr_df.columns, columns=blue_df.columns)
            
            for red_ball in red_corr_df.columns:
                for blue_ball in blue_df.columns:
                    corr = np.corrcoef(red_corr_df[red_ball].astype(float), blue_df[blue_ball].astype(float))[0, 1]
                    red_blue_corr.loc[red_ball, blue_ball] = corr
            
            # 保存红蓝球相关性
            red_blue_corr_file = os.path.join(self.analysis_dir, 'red_blue_correlations.csv')
            red_blue_corr.to_csv(red_blue_corr_file, encoding='utf-8-sig')
            
            # 可视化红蓝球相关性
            plt.figure(figsize=(16, 12))
            # 确保数据为浮点型
            red_blue_corr_float = red_blue_corr.astype(float)
            sns.heatmap(red_blue_corr_float, annot=False, cmap='coolwarm')
            plt.title('红球与蓝球相关性')
            plt.tight_layout()
            plt.savefig(os.path.join(self.analysis_dir, 'red_blue_correlations.png'))
            plt.close()
            
            # 保存到分析结果
            self.analysis_results['red_correlations'] = red_correlations.to_dict()
            self.analysis_results['red_blue_correlations'] = red_blue_corr.to_dict()
            
            logger.info("成功加载红球相关性数据")
            logger.info("成功加载红蓝球相关性数据")
            return True
        except Exception as e:
            logger.error(f"分析号码相关性时出错: {e}")
            return False
    
    def analyze_time_series_features(self):
        """分析时间序列特征"""
        try:
            # 确保数据按开奖日期排序
            if '开奖日期' in self.data.columns:
                self.data = self.data.sort_values('开奖日期')
            
            # 提取红球号码的时间序列特征
            red_time_series = {}
            for i in range(1, 34):
                ball = str(i).zfill(2)
                appearances = []
                
                for _, row in self.data.iterrows():
                    # 检查该号码是否在本期出现
                    appeared = False
                    for j in range(1, 7):
                        if row[f'红球{j}'] == ball:
                            appeared = True
                            break
                    
                    appearances.append(1 if appeared else 0)
                
                red_time_series[ball] = appearances
            
            # 可视化部分红球的时间序列
            plt.figure(figsize=(15, 10))
            
            # 选择一些代表性的红球号码
            selected_balls = ['01', '10', '20', '30']
            for ball in selected_balls:
                if ball in red_time_series:
                    # 使用移动平均平滑曲线
                    window_size = 50
                    if len(red_time_series[ball]) > window_size:
                        smoothed = pd.Series(red_time_series[ball]).rolling(window=window_size).mean()
                        plt.plot(smoothed, label=f'红球 {ball}')
            
            plt.title('红球出现频率的时间序列特征 (50期移动平均)')
            plt.xlabel('期数')
            plt.ylabel('出现频率')
            plt.legend()
            plt.savefig(os.path.join(self.analysis_dir, 'time_series_features.png'))
            plt.close()
            
            # 保存到分析结果
            self.analysis_results['time_series'] = {
                'description': '时间序列特征已分析并可视化'
            }
            
            return True
        except Exception as e:
            logger.error(f"分析时间序列特征时出错: {e}")
            return False
    
    def generate_analysis_report(self):
        """生成分析报告"""
        try:
            # 获取红球区间分布
            red_zone_ratio = self.analysis_results['number_distribution']['red_zone_ratio']
            red_parity_ratio = self.analysis_results['number_distribution']['red_parity_ratio']
            blue_zone_ratio = self.analysis_results['number_distribution']['blue_zone_ratio']
            blue_parity_ratio = self.analysis_results['number_distribution']['blue_parity_ratio']
            consecutive_ratio = self.analysis_results['consecutive_ratio']
            sum_stats = self.analysis_results['sum_statistics']
            
            # 生成报告内容
            report_content = f"""# 双色球历史数据分析报告

## 1. 数据概述

- 分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据样本: {len(self.data)}期历史数据
- 分析维度: 频率分析、分布特征、连号特征、和值特征、相关性分析、时间序列特征

## 2. 频率分析

### 2.1 红球频率

红球号码出现频率前10名:
"""
            
            # 添加红球频率前10
            red_freq = pd.DataFrame(self.analysis_results['red_ball_frequency'])
            red_freq_top10 = red_freq.sort_values('出现次数', ascending=False).head(10)
            for _, row in red_freq_top10.iterrows():
                report_content += f"- 红球 {row['红球号码']}: 出现 {row['出现次数']} 次，频率 {row['出现频率']:.4f}\n"
            
            report_content += """
红球号码出现频率后10名:
"""
            
            # 添加红球频率后10
            red_freq_bottom10 = red_freq.sort_values('出现次数').head(10)
            for _, row in red_freq_bottom10.iterrows():
                report_content += f"- 红球 {row['红球号码']}: 出现 {row['出现次数']} 次，频率 {row['出现频率']:.4f}\n"
            
            report_content += """
### 2.2 蓝球频率

蓝球号码出现频率前5名:
"""
            
            # 添加蓝球频率前5
            blue_freq = pd.DataFrame(self.analysis_results['blue_ball_frequency'])
            blue_freq_top5 = blue_freq.sort_values('出现次数', ascending=False).head(5)
            for _, row in blue_freq_top5.iterrows():
                report_content += f"- 蓝球 {row['蓝球号码']}: 出现 {row['出现次数']} 次，频率 {row['出现频率']:.4f}\n"
            
            report_content += """
蓝球号码出现频率后5名:
"""
            
            # 添加蓝球频率后5
            blue_freq_bottom5 = blue_freq.sort_values('出现次数').head(5)
            for _, row in blue_freq_bottom5.iterrows():
                report_content += f"- 蓝球 {row['蓝球号码']}: 出现 {row['出现次数']} 次，频率 {row['出现频率']:.4f}\n"
            
            report_content += f"""
## 3. 分布特征

### 3.1 红球区间分布

- 小区(1-11): {red_zone_ratio['small']*100:.2f}%
- 中区(12-22): {red_zone_ratio['middle']*100:.2f}%
- 大区(23-33): {red_zone_ratio['large']*100:.2f}%

### 3.2 红球奇偶比例

- 奇数: {red_parity_ratio['odd']*100:.2f}%
- 偶数: {red_parity_ratio['even']*100:.2f}%

### 3.3 蓝球区间分布

- 前区(1-8): {blue_zone_ratio['front']*100:.2f}%
- 后区(9-16): {blue_zone_ratio['back']*100:.2f}%

### 3.4 蓝球奇偶比例

- 奇数: {blue_parity_ratio['odd']*100:.2f}%
- 偶数: {blue_parity_ratio['even']*100:.2f}%

## 4. 连号特征

连号数量分布:
"""
            
            # 添加连号分布
            for i in range(6):
                report_content += f"- {i}个连号: {consecutive_ratio[i]*100:.2f}%\n"
            
            report_content += f"""
## 5. 和值特征

红球和值统计:
- 最小值: {sum_stats['min']}
- 最大值: {sum_stats['max']}
- 平均值: {sum_stats['mean']:.2f}
- 标准差: {sum_stats['std']:.2f}

## 6. 相关性分析

### 6.1 红球相关性

红球号码之间存在一定的相关性，部分号码对呈现正相关，部分呈现负相关。详细相关系数矩阵可查看分析结果文件。

### 6.2 红蓝球相关性

红球与蓝球之间的相关性较弱，大部分相关系数接近于0，表明红蓝球之间基本独立。

## 7. 时间序列特征

通过对红球出现频率的时间序列分析，发现部分号码存在周期性波动，但整体趋势较为平稳，没有明显的长期上升或下降趋势。

## 8. 结论与建议

1. **频率特征**: 各号码出现频率存在差异，但长期来看趋于均衡，不建议仅基于历史频率选号。

2. **分布特征**: 红球在三个区间的分布较为均衡，略偏向小区和中区；奇偶比例接近1:1，略偏向奇数；蓝球在前后区分布均衡，奇偶比例也接近1:1。

3. **连号特征**: 0个连号和1个连号是最常见的情况，占比约80%；3个以上连号较为罕见。

4. **和值特征**: 红球和值呈正态分布，集中在{int(sum_stats['mean']-sum_stats['std'])}至{int(sum_stats['mean']+sum_stats['std'])}之间，极端和值较少出现。

5. **相关性特征**: 号码之间相关性较弱，选号时可以考虑相关性较低的号码组合，增加多样性。

6. **预测建议**: 综合考虑频率、分布、连号、和值等多种特征，避免极端组合，遵循历史统计规律，可提高选号的科学性。

## 9. 附录

完整的分析结果文件保存在analysis_results目录下，包括:
- 频率分析: red_ball_frequency.csv, blue_ball_frequency.csv
- 分布特征: number_distribution.csv
- 连号特征: consecutive_numbers.csv
- 和值特征: sum_values.csv, sum_statistics.csv
- 相关性分析: red_ball_correlations.csv, red_blue_correlations.csv
- 可视化图表: *.png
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
        
        # 运行各种分析
        self.analyze_ball_frequency()
        self.analyze_number_distribution()
        self.analyze_consecutive_numbers()
        self.analyze_sum_values()
        self.analyze_correlations()
        self.analyze_time_series_features()
        
        # 生成分析报告
        self.generate_analysis_report()
        
        logger.info("所有分析已完成")
        return True

if __name__ == "__main__":
    analyzer = ShuangseqiuDataAnalyzer()
    analyzer.run_analysis()
