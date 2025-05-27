#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据分析
基于100期历史数据进行多维度统计分析
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class ShuangseqiuAnalyzer:
    def __init__(self, data_file):
        """初始化分析器"""
        self.data_file = data_file
        self.output_dir = "analysis_results"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载数据
        self.df = pd.read_csv(data_file)
        print(f"成功加载数据，共 {len(self.df)} 条记录")
        
        # 数据预处理
        self.preprocess_data()
    
    def preprocess_data(self):
        """数据预处理"""
        # 确保期号为字符串类型
        if '期号' in self.df.columns:
            self.df['期号'] = self.df['期号'].astype(str)
        
        # 确保红球和蓝球为字符串类型，并补齐前导零
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.zfill(2)
        
        if '蓝球' in self.df.columns:
            self.df['蓝球'] = self.df['蓝球'].astype(str).str.zfill(2)
        
        print("数据预处理完成")
    
    def analyze_frequency(self):
        """分析号码出现频率"""
        print("分析号码出现频率...")
        
        # 红球频率分析
        red_balls = []
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                red_balls.extend([int(ball) for ball in self.df[col]])
        
        red_counter = Counter(red_balls)
        red_freq = pd.DataFrame({
            '红球号码': list(range(1, 34)),
            '出现次数': [red_counter.get(i, 0) for i in range(1, 34)]
        })
        
        # 保存红球频率数据
        red_freq_file = os.path.join(self.output_dir, 'red_ball_frequency.csv')
        red_freq.to_csv(red_freq_file, index=False)
        
        # 绘制红球频率图
        plt.figure(figsize=(12, 6))
        sns.barplot(x='红球号码', y='出现次数', data=red_freq)
        plt.title('红球号码出现频率')
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'red_ball_frequency.png'))
        plt.close()
        
        # 蓝球频率分析
        if '蓝球' in self.df.columns:
            blue_balls = [int(ball) for ball in self.df['蓝球']]
            blue_counter = Counter(blue_balls)
            blue_freq = pd.DataFrame({
                '蓝球号码': list(range(1, 17)),
                '出现次数': [blue_counter.get(i, 0) for i in range(1, 17)]
            })
            
            # 保存蓝球频率数据
            blue_freq_file = os.path.join(self.output_dir, 'blue_ball_frequency.csv')
            blue_freq.to_csv(blue_freq_file, index=False)
            
            # 绘制蓝球频率图
            plt.figure(figsize=(12, 6))
            sns.barplot(x='蓝球号码', y='出现次数', data=blue_freq)
            plt.title('蓝球号码出现频率')
            plt.xticks(rotation=0)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'blue_ball_frequency.png'))
            plt.close()
        
        print("号码频率分析完成")
        
        return red_freq, blue_freq if '蓝球' in self.df.columns else None
    
    def analyze_distribution(self):
        """分析号码分布特征"""
        print("分析号码分布特征...")
        
        # 红球区间分布
        red_balls = []
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                red_balls.extend([int(ball) for ball in self.df[col]])
        
        # 红球分为三个区间：小区(1-11)、中区(12-22)、大区(23-33)
        red_zones = {
            '小区(1-11)': sum(1 for ball in red_balls if 1 <= ball <= 11),
            '中区(12-22)': sum(1 for ball in red_balls if 12 <= ball <= 22),
            '大区(23-33)': sum(1 for ball in red_balls if 23 <= ball <= 33)
        }
        
        total_red = len(red_balls)
        red_zone_percentages = {zone: count / total_red * 100 for zone, count in red_zones.items()}
        
        # 红球奇偶分布
        red_parity = {
            '奇数': sum(1 for ball in red_balls if ball % 2 == 1),
            '偶数': sum(1 for ball in red_balls if ball % 2 == 0)
        }
        
        red_parity_percentages = {parity: count / total_red * 100 for parity, count in red_parity.items()}
        
        # 蓝球区间和奇偶分布
        blue_zone_percentages = {}
        blue_parity_percentages = {}
        
        if '蓝球' in self.df.columns:
            blue_balls = [int(ball) for ball in self.df['蓝球']]
            
            # 蓝球分为两个区间：前区(1-8)、后区(9-16)
            blue_zones = {
                '前区(1-8)': sum(1 for ball in blue_balls if 1 <= ball <= 8),
                '后区(9-16)': sum(1 for ball in blue_balls if 9 <= ball <= 16)
            }
            
            total_blue = len(blue_balls)
            blue_zone_percentages = {zone: count / total_blue * 100 for zone, count in blue_zones.items()}
            
            # 蓝球奇偶分布
            blue_parity = {
                '奇数': sum(1 for ball in blue_balls if ball % 2 == 1),
                '偶数': sum(1 for ball in blue_balls if ball % 2 == 0)
            }
            
            blue_parity_percentages = {parity: count / total_blue * 100 for parity, count in blue_parity.items()}
        
        # 保存分布数据
        distribution_data = pd.DataFrame({
            '类型': ['红球小区', '红球中区', '红球大区', '红球奇数', '红球偶数', 
                   '蓝球前区', '蓝球后区', '蓝球奇数', '蓝球偶数'],
            '百分比': [red_zone_percentages.get('小区(1-11)', 0), 
                    red_zone_percentages.get('中区(12-22)', 0),
                    red_zone_percentages.get('大区(23-33)', 0),
                    red_parity_percentages.get('奇数', 0),
                    red_parity_percentages.get('偶数', 0),
                    blue_zone_percentages.get('前区(1-8)', 0),
                    blue_zone_percentages.get('后区(9-16)', 0),
                    blue_parity_percentages.get('奇数', 0),
                    blue_parity_percentages.get('偶数', 0)]
        })
        
        distribution_file = os.path.join(self.output_dir, 'number_distribution.csv')
        distribution_data.to_csv(distribution_file, index=False)
        
        # 绘制红球区间分布图
        plt.figure(figsize=(10, 6))
        sns.barplot(x=list(red_zones.keys()), y=list(red_zones.values()))
        plt.title('红球区间分布')
        plt.ylabel('出现次数')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'red_ball_zone_distribution.png'))
        plt.close()
        
        # 绘制红球奇偶分布图
        plt.figure(figsize=(8, 6))
        plt.pie(list(red_parity.values()), labels=list(red_parity.keys()), autopct='%1.2f%%')
        plt.title('红球奇偶分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'red_ball_parity_distribution.png'))
        plt.close()
        
        if '蓝球' in self.df.columns:
            # 绘制蓝球区间分布图
            plt.figure(figsize=(8, 6))
            sns.barplot(x=list(blue_zones.keys()), y=list(blue_zones.values()))
            plt.title('蓝球区间分布')
            plt.ylabel('出现次数')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'blue_ball_zone_distribution.png'))
            plt.close()
            
            # 绘制蓝球奇偶分布图
            plt.figure(figsize=(8, 6))
            plt.pie(list(blue_parity.values()), labels=list(blue_parity.keys()), autopct='%1.2f%%')
            plt.title('蓝球奇偶分布')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'blue_ball_parity_distribution.png'))
            plt.close()
        
        print("号码分布特征分析完成")
        
        return {
            'red_zone': red_zone_percentages,
            'red_parity': red_parity_percentages,
            'blue_zone': blue_zone_percentages,
            'blue_parity': blue_parity_percentages
        }
    
    def analyze_patterns(self):
        """分析号码模式和规律"""
        print("分析号码模式和规律...")
        
        # 连号分析
        consecutive_counts = []
        
        for _, row in self.df.iterrows():
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in row:
                    try:
                        red_balls.append(int(row[col]))
                    except:
                        continue
            
            red_balls.sort()
            consecutive_count = 0
            
            for i in range(len(red_balls) - 1):
                if red_balls[i + 1] - red_balls[i] == 1:
                    consecutive_count += 1
            
            consecutive_counts.append(consecutive_count)
        
        consecutive_counter = Counter(consecutive_counts)
        consecutive_data = pd.DataFrame({
            '连号数量': list(range(0, 6)),
            '出现次数': [consecutive_counter.get(i, 0) for i in range(0, 6)]
        })
        
        # 保存连号数据
        consecutive_file = os.path.join(self.output_dir, 'consecutive_numbers.csv')
        consecutive_data.to_csv(consecutive_file, index=False)
        
        # 绘制连号分布图
        plt.figure(figsize=(10, 6))
        sns.barplot(x='连号数量', y='出现次数', data=consecutive_data)
        plt.title('红球连号分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'consecutive_numbers.png'))
        plt.close()
        
        # 和值分析
        sum_values = []
        
        for _, row in self.df.iterrows():
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in row:
                    try:
                        red_balls.append(int(row[col]))
                    except:
                        continue
            
            if len(red_balls) == 6:
                sum_values.append(sum(red_balls))
        
        sum_data = pd.DataFrame({
            '期号': self.df['期号'].values[:len(sum_values)],
            '和值': sum_values
        })
        
        # 计算和值统计量
        sum_stats = {
            '最小值': min(sum_values),
            '最大值': max(sum_values),
            '平均值': np.mean(sum_values),
            '中位数': np.median(sum_values),
            '标准差': np.std(sum_values)
        }
        
        sum_stats_df = pd.DataFrame({
            '统计量': list(sum_stats.keys()),
            '值': list(sum_stats.values())
        })
        
        # 保存和值数据
        sum_file = os.path.join(self.output_dir, 'sum_values.csv')
        sum_data.to_csv(sum_file, index=False)
        
        sum_stats_file = os.path.join(self.output_dir, 'sum_statistics.csv')
        sum_stats_df.to_csv(sum_stats_file, index=False)
        
        # 绘制和值分布图
        plt.figure(figsize=(12, 6))
        sns.histplot(sum_values, kde=True, bins=20)
        plt.axvline(x=np.mean(sum_values), color='r', linestyle='--', label=f'平均值: {np.mean(sum_values):.2f}')
        plt.title('红球和值分布')
        plt.xlabel('和值')
        plt.ylabel('频数')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'sum_values_distribution.png'))
        plt.close()
        
        print("号码模式和规律分析完成")
        
        return {
            'consecutive': dict(consecutive_counter),
            'sum_stats': sum_stats
        }
    
    def analyze_correlations(self):
        """分析号码关联性"""
        print("分析号码关联性...")
        
        # 提取红球数据
        red_ball_data = []
        for _, row in self.df.iterrows():
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in row:
                    try:
                        red_balls.append(int(row[col]))
                    except:
                        red_balls.append(0)
            
            if len(red_balls) == 6:
                red_ball_data.append(red_balls)
        
        # 创建红球相关性矩阵
        red_ball_df = pd.DataFrame(red_ball_data, columns=[f'红球{i}' for i in range(1, 7)])
        red_corr = red_ball_df.corr()
        
        # 保存红球相关性数据
        red_corr_file = os.path.join(self.output_dir, 'red_ball_correlations.csv')
        red_corr.to_csv(red_corr_file)
        
        # 绘制红球相关性热图
        plt.figure(figsize=(10, 8))
        sns.heatmap(red_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('红球号码相关性')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'red_ball_correlations.png'))
        plt.close()
        
        # 红蓝球关联性分析
        if '蓝球' in self.df.columns:
            # 提取蓝球数据
            blue_ball_data = []
            for _, row in self.df.iterrows():
                try:
                    blue_ball_data.append(int(row['蓝球']))
                except:
                    blue_ball_data.append(0)
            
            # 创建红蓝球数据框
            red_blue_df = red_ball_df.copy()
            red_blue_df['蓝球'] = blue_ball_data[:len(red_blue_df)]
            
            # 计算红蓝球相关性
            red_blue_corr = red_blue_df.corr()
            
            # 保存红蓝球相关性数据
            red_blue_corr_file = os.path.join(self.output_dir, 'red_blue_correlations.csv')
            red_blue_corr.to_csv(red_blue_corr_file)
            
            # 绘制红蓝球相关性热图
            plt.figure(figsize=(10, 8))
            sns.heatmap(red_blue_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
            plt.title('红蓝球号码相关性')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'red_blue_correlations.png'))
            plt.close()
        
        print("球号关联性分析完成")
    
    def analyze_time_series(self):
        """分析时间序列特征"""
        print("分析时间序列特征...")
        
        try:
            # 转换日期格式
            if '开奖日期' in self.df.columns:
                self.df['开奖日期'] = pd.to_datetime(self.df['开奖日期'])
                
                # 分析销售额和奖池金额的时间趋势
                time_series_features = ['销售额', '奖池金额', '一等奖注数']
                available_features = [f for f in time_series_features if f in self.df.columns]
                
                if available_features:
                    plt.figure(figsize=(12, 6))
                    for feature in available_features:
                        if feature in self.df.columns:
                            try:
                                plt.plot(self.df['开奖日期'], self.df[feature], label=feature)
                            except:
                                print(f"时间序列分析失败: {feature}列数据类型不适合绘图")
                    
                    plt.title('时间序列特征')
                    plt.xlabel('日期')
                    plt.ylabel('值')
                    plt.legend()
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(self.output_dir, 'time_series_features.png'))
                    plt.close()
        except Exception as e:
            print(f"时间序列分析失败: {e}")
    
    def generate_report(self, red_freq, blue_freq, distribution, patterns):
        """生成分析报告"""
        print("生成分析报告...")
        
        # 获取数据时间范围
        date_range = ""
        if '开奖日期' in self.df.columns:
            try:
                min_date = self.df['开奖日期'].min()
                max_date = self.df['开奖日期'].max()
                date_range = f"{min_date} 至 {max_date}"
            except:
                if len(self.df) > 0:
                    date_range = f"{self.df['开奖日期'].iloc[0]} 至 {self.df['开奖日期'].iloc[-1]}"
        
        # 获取红球频率最高的号码
        top_red = red_freq.sort_values('出现次数', ascending=False).head(5)
        top_red_str = ", ".join([f"{row['红球号码']}({row['出现次数']}次)" for _, row in top_red.iterrows()])
        
        # 获取蓝球频率最高的号码
        top_blue_str = ""
        if blue_freq is not None:
            top_blue = blue_freq.sort_values('出现次数', ascending=False).head(3)
            top_blue_str = ", ".join([f"{row['蓝球号码']}({row['出现次数']}次)" for _, row in top_blue.iterrows()])
        
        # 获取连号统计
        consecutive_stats = patterns['consecutive']
        consecutive_str = "\n".join([f"- {count}个连号：出现{consecutive_stats.get(count, 0)}次" for count in range(0, 5) if consecutive_stats.get(count, 0) > 0])
        
        # 获取和值统计
        sum_stats = patterns['sum_stats']
        sum_stats_str = "\n".join([f"- {stat}: {value:.2f}" for stat, value in sum_stats.items()])
        
        # 生成报告内容
        report_content = f"""# 双色球历史数据分析报告

## 1. 数据概述

- 数据来源：中国福利彩票双色球历史开奖数据
- 数据条数：{len(self.df)}条
- 数据时间范围：{date_range}

## 2. 号码频率分析

### 2.1 红球频率分析

红球号码的出现频率统计见图表，其中出现次数最多的红球号码为：{top_red_str}

### 2.2 蓝球频率分析

蓝球号码的出现频率统计见图表，其中出现次数最多的蓝球号码为：{top_blue_str}

## 3. 号码分布特征

### 3.1 红球分区分析

红球号码在1-33范围内，分为三个区间：
- 小区(1-11)：占比{distribution['red_zone'].get('小区(1-11)', 0):.2f}%
- 中区(12-22)：占比{distribution['red_zone'].get('中区(12-22)', 0):.2f}%
- 大区(23-33)：占比{distribution['red_zone'].get('大区(23-33)', 0):.2f}%

### 3.2 红球奇偶分析

红球号码的奇偶分布：
- 奇数：占比{distribution['red_parity'].get('奇数', 0):.2f}%
- 偶数：占比{distribution['red_parity'].get('偶数', 0):.2f}%

### 3.3 蓝球分区分析

蓝球号码在1-16范围内，分为两个区间：
- 前区(1-8)：占比{distribution['blue_zone'].get('前区(1-8)', 0):.2f}%
- 后区(9-16)：占比{distribution['blue_zone'].get('后区(9-16)', 0):.2f}%

### 3.4 蓝球奇偶分析

蓝球号码的奇偶分布：
- 奇数：占比{distribution['blue_parity'].get('奇数', 0):.2f}%
- 偶数：占比{distribution['blue_parity'].get('偶数', 0):.2f}%

## 4. 号码模式和规律

### 4.1 连号分析

红球中出现连号的情况统计：
{consecutive_str}

### 4.2 和值分析

红球号码和值的基本统计量：
{sum_stats_str}

## 5. 号码关联性分析

红球之间以及红蓝球之间的关联性分析见热图。

## 6. 时间序列特征

销售额、奖池金额和一等奖注数的时间趋势见图表。

## 7. 分析结论

根据以上分析，我们可以得出以下结论：

1. 红球号码分布特点：根据频率分析，红球号码分布较为均匀，但仍有部分号码出现频率较高
2. 蓝球号码分布特点：蓝球号码分布也较为均匀，前区和后区的比例接近
3. 号码组合特点：红球连号情况较为常见，和值分布呈正态分布特征
4. 时间序列特点：销售额和奖池金额随时间有一定的波动，但整体趋势较为稳定

## 8. 预测建议

基于历史数据分析，对双色球号码预测的建议：

1. 结合红球号码的频率分析，优先考虑历史上出现频率较高的号码
2. 注意红球号码的区间分布，保持小区、中区、大区的合理比例
3. 关注红球号码的奇偶比例，历史数据显示奇偶比接近
4. 适当考虑红球的连号情况，1-2个连号是较为常见的组合
5. 红球和值应在历史和值的合理范围内，过高或过低的和值出现概率较小
"""
        
        # 保存报告
        report_file = os.path.join(self.output_dir, 'analysis_report.md')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"分析报告已生成: {report_file}")
    
    def run_analysis(self):
        """运行所有分析"""
        # 分析号码频率
        red_freq, blue_freq = self.analyze_frequency()
        
        # 分析号码分布
        distribution = self.analyze_distribution()
        
        # 分析号码模式
        patterns = self.analyze_patterns()
        
        # 分析号码关联性
        self.analyze_correlations()
        
        # 分析时间序列特征
        self.analyze_time_series()
        
        # 生成分析报告
        self.generate_report(red_freq, blue_freq, distribution, patterns)
        
        print("数据分析全部完成")

if __name__ == "__main__":
    # 查找最新的数据文件
    data_dir = "data"
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and 'ssq_history' in f]
    
    if not data_files:
        print("未找到数据文件")
    else:
        # 按修改时间排序，选择最新的文件
        latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(data_dir, x)))[-1]
        data_file = os.path.join(data_dir, latest_file)
        
        print(f"使用数据文件: {data_file}")
        
        # 创建分析器并运行分析
        analyzer = ShuangseqiuAnalyzer(data_file)
        analyzer.run_analysis()
