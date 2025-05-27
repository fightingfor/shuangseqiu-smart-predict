#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据分析
用于分析双色球历史开奖数据，为预测算法提供依据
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
        self.data_dir = "analysis_results"
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 加载数据
        self.df = pd.read_csv(data_file)
        print(f"成功加载数据，共 {len(self.df)} 条记录")
        
        # 数据预处理
        self.preprocess_data()
    
    def preprocess_data(self):
        """数据预处理"""
        # 确保期号为字符串类型
        self.df['期号'] = self.df['期号'].astype(str)
        
        # 确保日期格式正确
        try:
            self.df['开奖日期'] = pd.to_datetime(self.df['开奖日期'])
        except:
            print("日期格式转换失败，保持原格式")
        
        # 确保红球和蓝球为字符串类型，并补齐前导零
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.zfill(2)
        
        if '蓝球' in self.df.columns:
            self.df['蓝球'] = self.df['蓝球'].astype(str).str.zfill(2)
        
        # 转换销售额和奖金为数值类型
        numeric_cols = ['销售额', '一等奖奖金', '二等奖奖金', '三等奖奖金', '奖池金额']
        for col in numeric_cols:
            if col in self.df.columns:
                try:
                    self.df[col] = pd.to_numeric(self.df[col].str.replace(',', ''), errors='coerce')
                except:
                    try:
                        self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                    except:
                        print(f"{col} 转换为数值类型失败")
        
        # 转换奖项注数为数值类型
        count_cols = ['一等奖注数', '二等奖注数', '三等奖注数']
        for col in count_cols:
            if col in self.df.columns:
                try:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                except:
                    print(f"{col} 转换为数值类型失败")
        
        print("数据预处理完成")
    
    def analyze_ball_frequency(self):
        """分析红球和蓝球的出现频率"""
        print("分析红球和蓝球的出现频率...")
        
        # 红球频率分析
        red_balls = []
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                red_balls.extend(self.df[col].tolist())
        
        red_counter = Counter(red_balls)
        red_freq = pd.DataFrame({
            '红球号码': list(red_counter.keys()),
            '出现次数': list(red_counter.values())
        })
        red_freq = red_freq.sort_values('红球号码')
        
        # 蓝球频率分析
        if '蓝球' in self.df.columns:
            blue_counter = Counter(self.df['蓝球'].tolist())
            blue_freq = pd.DataFrame({
                '蓝球号码': list(blue_counter.keys()),
                '出现次数': list(blue_counter.values())
            })
            blue_freq = blue_freq.sort_values('蓝球号码')
        
        # 保存频率数据
        red_freq.to_csv(os.path.join(self.data_dir, 'red_ball_frequency.csv'), index=False)
        if '蓝球' in self.df.columns:
            blue_freq.to_csv(os.path.join(self.data_dir, 'blue_ball_frequency.csv'), index=False)
        
        # 绘制红球频率图
        plt.figure(figsize=(12, 6))
        sns.barplot(x='红球号码', y='出现次数', data=red_freq)
        plt.title('红球出现频率分析')
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'red_ball_frequency.png'))
        
        # 绘制蓝球频率图
        if '蓝球' in self.df.columns:
            plt.figure(figsize=(10, 6))
            sns.barplot(x='蓝球号码', y='出现次数', data=blue_freq)
            plt.title('蓝球出现频率分析')
            plt.xticks(rotation=90)
            plt.tight_layout()
            plt.savefig(os.path.join(self.data_dir, 'blue_ball_frequency.png'))
        
        print("球号频率分析完成")
        return red_freq, blue_freq if '蓝球' in self.df.columns else None
    
    def analyze_number_distribution(self):
        """分析号码的分布特征"""
        print("分析号码的分布特征...")
        
        # 红球分区分析（1-33分为三区）
        red_zones = {'小区(1-11)': 0, '中区(12-22)': 0, '大区(23-33)': 0}
        
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                for ball in self.df[col]:
                    try:
                        num = int(ball)
                        if 1 <= num <= 11:
                            red_zones['小区(1-11)'] += 1
                        elif 12 <= num <= 22:
                            red_zones['中区(12-22)'] += 1
                        elif 23 <= num <= 33:
                            red_zones['大区(23-33)'] += 1
                    except:
                        pass
        
        # 红球奇偶分析
        red_parity = {'奇数': 0, '偶数': 0}
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                for ball in self.df[col]:
                    try:
                        num = int(ball)
                        if num % 2 == 0:
                            red_parity['偶数'] += 1
                        else:
                            red_parity['奇数'] += 1
                    except:
                        pass
        
        # 蓝球分区分析（1-16分为两区）
        blue_zones = {'前区(1-8)': 0, '后区(9-16)': 0}
        if '蓝球' in self.df.columns:
            for ball in self.df['蓝球']:
                try:
                    num = int(ball)
                    if 1 <= num <= 8:
                        blue_zones['前区(1-8)'] += 1
                    elif 9 <= num <= 16:
                        blue_zones['后区(9-16)'] += 1
                except:
                    pass
        
        # 蓝球奇偶分析
        blue_parity = {'奇数': 0, '偶数': 0}
        if '蓝球' in self.df.columns:
            for ball in self.df['蓝球']:
                try:
                    num = int(ball)
                    if num % 2 == 0:
                        blue_parity['偶数'] += 1
                    else:
                        blue_parity['奇数'] += 1
                except:
                    pass
        
        # 保存分析结果
        distribution_results = {
            '红球分区': red_zones,
            '红球奇偶': red_parity,
            '蓝球分区': blue_zones,
            '蓝球奇偶': blue_parity
        }
        
        # 将结果转换为DataFrame并保存
        dist_df = pd.DataFrame({
            '分析项': ['红球分区-小区', '红球分区-中区', '红球分区-大区', 
                     '红球奇偶-奇数', '红球奇偶-偶数',
                     '蓝球分区-前区', '蓝球分区-后区',
                     '蓝球奇偶-奇数', '蓝球奇偶-偶数'],
            '数量': [red_zones['小区(1-11)'], red_zones['中区(12-22)'], red_zones['大区(23-33)'],
                   red_parity['奇数'], red_parity['偶数'],
                   blue_zones['前区(1-8)'], blue_zones['后区(9-16)'],
                   blue_parity['奇数'], blue_parity['偶数']]
        })
        dist_df.to_csv(os.path.join(self.data_dir, 'number_distribution.csv'), index=False)
        
        # 绘制红球分区图
        plt.figure(figsize=(10, 6))
        sns.barplot(x=['小区(1-11)', '中区(12-22)', '大区(23-33)'], 
                   y=[red_zones['小区(1-11)'], red_zones['中区(12-22)'], red_zones['大区(23-33)']])
        plt.title('红球分区分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'red_ball_zone_distribution.png'))
        
        # 绘制红球奇偶图
        plt.figure(figsize=(8, 6))
        plt.pie([red_parity['奇数'], red_parity['偶数']], 
               labels=['奇数', '偶数'], 
               autopct='%1.1f%%')
        plt.title('红球奇偶分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'red_ball_parity_distribution.png'))
        
        # 绘制蓝球分区图
        plt.figure(figsize=(8, 6))
        sns.barplot(x=['前区(1-8)', '后区(9-16)'], 
                   y=[blue_zones['前区(1-8)'], blue_zones['后区(9-16)']])
        plt.title('蓝球分区分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'blue_ball_zone_distribution.png'))
        
        # 绘制蓝球奇偶图
        plt.figure(figsize=(8, 6))
        plt.pie([blue_parity['奇数'], blue_parity['偶数']], 
               labels=['奇数', '偶数'], 
               autopct='%1.1f%%')
        plt.title('蓝球奇偶分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'blue_ball_parity_distribution.png'))
        
        print("号码分布特征分析完成")
        return distribution_results
    
    def analyze_number_patterns(self):
        """分析号码的模式和规律"""
        print("分析号码的模式和规律...")
        
        # 分析连号情况
        consecutive_counts = []
        for _, row in self.df.iterrows():
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in row:
                    try:
                        red_balls.append(int(row[col]))
                    except:
                        pass
            
            red_balls.sort()
            consecutive_count = 0
            for i in range(len(red_balls) - 1):
                if red_balls[i + 1] - red_balls[i] == 1:
                    consecutive_count += 1
            
            consecutive_counts.append(consecutive_count)
        
        # 统计连号情况
        consecutive_stats = Counter(consecutive_counts)
        consecutive_df = pd.DataFrame({
            '连号数量': list(consecutive_stats.keys()),
            '出现次数': list(consecutive_stats.values())
        })
        consecutive_df = consecutive_df.sort_values('连号数量')
        consecutive_df.to_csv(os.path.join(self.data_dir, 'consecutive_numbers.csv'), index=False)
        
        # 绘制连号统计图
        plt.figure(figsize=(10, 6))
        sns.barplot(x='连号数量', y='出现次数', data=consecutive_df)
        plt.title('红球连号情况统计')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'consecutive_numbers.png'))
        
        # 分析和值分布
        sum_values = []
        for _, row in self.df.iterrows():
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in row:
                    try:
                        red_balls.append(int(row[col]))
                    except:
                        pass
            
            if len(red_balls) == 6:
                sum_values.append(sum(red_balls))
        
        # 统计和值分布
        sum_stats = Counter(sum_values)
        sum_df = pd.DataFrame({
            '和值': list(sum_stats.keys()),
            '出现次数': list(sum_stats.values())
        })
        sum_df = sum_df.sort_values('和值')
        sum_df.to_csv(os.path.join(self.data_dir, 'sum_values.csv'), index=False)
        
        # 绘制和值分布图
        plt.figure(figsize=(12, 6))
        sns.histplot(sum_values, bins=20, kde=True)
        plt.title('红球和值分布')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'sum_values_distribution.png'))
        
        # 计算基本统计量
        sum_stats = {
            '最小值': min(sum_values) if sum_values else None,
            '最大值': max(sum_values) if sum_values else None,
            '平均值': np.mean(sum_values) if sum_values else None,
            '中位数': np.median(sum_values) if sum_values else None,
            '标准差': np.std(sum_values) if sum_values else None
        }
        
        sum_stats_df = pd.DataFrame({
            '统计量': list(sum_stats.keys()),
            '值': list(sum_stats.values())
        })
        sum_stats_df.to_csv(os.path.join(self.data_dir, 'sum_statistics.csv'), index=False)
        
        print("号码模式和规律分析完成")
        return {'consecutive_stats': consecutive_stats, 'sum_stats': sum_stats}
    
    def analyze_ball_correlations(self):
        """分析红球之间以及红蓝球之间的关联性"""
        print("分析球号之间的关联性...")
        
        # 创建红球矩阵
        red_matrix = np.zeros((34, 34))  # 红球1-33
        
        for _, row in self.df.iterrows():
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in row:
                    try:
                        red_balls.append(int(row[col]))
                    except:
                        pass
            
            # 统计红球之间的共现关系
            for i in range(len(red_balls)):
                for j in range(i + 1, len(red_balls)):
                    red_matrix[red_balls[i], red_balls[j]] += 1
                    red_matrix[red_balls[j], red_balls[i]] += 1
        
        # 保存红球关联矩阵
        red_corr_df = pd.DataFrame(red_matrix[1:34, 1:34])
        red_corr_df.index = range(1, 34)
        red_corr_df.columns = range(1, 34)
        red_corr_df.to_csv(os.path.join(self.data_dir, 'red_ball_correlations.csv'))
        
        # 绘制红球关联热图
        plt.figure(figsize=(12, 10))
        sns.heatmap(red_matrix[1:34, 1:34], cmap='YlOrRd')
        plt.title('红球号码关联热图')
        plt.tight_layout()
        plt.savefig(os.path.join(self.data_dir, 'red_ball_correlations.png'))
        
        # 分析红蓝球关联
        if '蓝球' in self.df.columns:
            red_blue_matrix = np.zeros((34, 17))  # 红球1-33，蓝球1-16
            
            for _, row in self.df.iterrows():
                red_balls = []
                for i in range(1, 7):
                    col = f'红球{i}'
                    if col in row:
                        try:
                            red_balls.append(int(row[col]))
                        except:
                            pass
                
                try:
                    blue_ball = int(row['蓝球'])
                    # 统计红蓝球的关联关系
                    for red in red_balls:
                        red_blue_matrix[red, blue_ball] += 1
                except:
                    pass
            
            # 保存红蓝球关联矩阵
            red_blue_corr_df = pd.DataFrame(red_blue_matrix[1:34, 1:17])
            red_blue_corr_df.index = range(1, 34)
            red_blue_corr_df.columns = range(1, 17)
            red_blue_corr_df.to_csv(os.path.join(self.data_dir, 'red_blue_correlations.csv'))
            
            # 绘制红蓝球关联热图
            plt.figure(figsize=(12, 10))
            sns.heatmap(red_blue_matrix[1:34, 1:17], cmap='coolwarm')
            plt.title('红蓝球号码关联热图')
            plt.tight_layout()
            plt.savefig(os.path.join(self.data_dir, 'red_blue_correlations.png'))
        
        print("球号关联性分析完成")
    
    def analyze_time_series(self):
        """分析时间序列特征"""
        print("分析时间序列特征...")
        
        # 检查是否有日期列并且格式正确
        if '开奖日期' not in self.df.columns:
            print("数据中没有开奖日期列，无法进行时间序列分析")
            return
        
        try:
            # 确保日期格式正确
            self.df['开奖日期'] = pd.to_datetime(self.df['开奖日期'])
            
            # 按日期排序
            self.df = self.df.sort_values('开奖日期')
            
            # 分析销售额的时间趋势
            if '销售额' in self.df.columns:
                plt.figure(figsize=(12, 6))
                plt.plot(self.df['开奖日期'], self.df['销售额'], marker='o')
                plt.title('双色球销售额时间趋势')
                plt.xlabel('开奖日期')
                plt.ylabel('销售额')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(os.path.join(self.data_dir, 'sales_time_trend.png'))
            
            # 分析奖池金额的时间趋势
            if '奖池金额' in self.df.columns:
                plt.figure(figsize=(12, 6))
                plt.plot(self.df['开奖日期'], self.df['奖池金额'], marker='o', color='green')
                plt.title('双色球奖池金额时间趋势')
                plt.xlabel('开奖日期')
                plt.ylabel('奖池金额')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(os.path.join(self.data_dir, 'pool_time_trend.png'))
            
            # 分析一等奖注数的时间趋势
            if '一等奖注数' in self.df.columns:
                plt.figure(figsize=(12, 6))
                plt.plot(self.df['开奖日期'], self.df['一等奖注数'], marker='o', color='red')
                plt.title('双色球一等奖注数时间趋势')
                plt.xlabel('开奖日期')
                plt.ylabel('一等奖注数')
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(os.path.join(self.data_dir, 'first_prize_count_trend.png'))
            
            print("时间序列特征分析完成")
        except Exception as e:
            print(f"时间序列分析失败: {e}")
    
    def generate_analysis_report(self):
        """生成分析报告"""
        print("生成分析报告...")
        
        report_content = """# 双色球历史数据分析报告

## 1. 数据概述

- 数据来源：中彩网双色球历史开奖数据
- 数据条数：{data_count}条
- 数据时间范围：{date_range}

## 2. 号码频率分析

### 2.1 红球频率分析

红球号码的出现频率统计见图表，其中出现次数最多的红球号码为：{top_red_balls}

### 2.2 蓝球频率分析

蓝球号码的出现频率统计见图表，其中出现次数最多的蓝球号码为：{top_blue_balls}

## 3. 号码分布特征

### 3.1 红球分区分析

红球号码在1-33范围内，分为三个区间：
- 小区(1-11)：占比{red_small_zone_percent:.2f}%
- 中区(12-22)：占比{red_middle_zone_percent:.2f}%
- 大区(23-33)：占比{red_large_zone_percent:.2f}%

### 3.2 红球奇偶分析

红球号码的奇偶分布：
- 奇数：占比{red_odd_percent:.2f}%
- 偶数：占比{red_even_percent:.2f}%

### 3.3 蓝球分区分析

蓝球号码在1-16范围内，分为两个区间：
- 前区(1-8)：占比{blue_front_zone_percent:.2f}%
- 后区(9-16)：占比{blue_back_zone_percent:.2f}%

### 3.4 蓝球奇偶分析

蓝球号码的奇偶分布：
- 奇数：占比{blue_odd_percent:.2f}%
- 偶数：占比{blue_even_percent:.2f}%

## 4. 号码模式和规律

### 4.1 连号分析

红球中出现连号的情况统计：
{consecutive_stats}

### 4.2 和值分析

红球号码和值的基本统计量：
- 最小值：{sum_min}
- 最大值：{sum_max}
- 平均值：{sum_mean:.2f}
- 中位数：{sum_median:.2f}
- 标准差：{sum_std:.2f}

## 5. 号码关联性分析

红球之间以及红蓝球之间的关联性分析见热图。

## 6. 时间序列特征

销售额、奖池金额和一等奖注数的时间趋势见图表。

## 7. 分析结论

根据以上分析，我们可以得出以下结论：

1. 红球号码分布特点：{red_ball_conclusion}
2. 蓝球号码分布特点：{blue_ball_conclusion}
3. 号码组合特点：{combination_conclusion}
4. 时间序列特点：{time_series_conclusion}

## 8. 预测建议

基于历史数据分析，对双色球号码预测的建议：

1. {prediction_suggestion1}
2. {prediction_suggestion2}
3. {prediction_suggestion3}
4. {prediction_suggestion4}
5. {prediction_suggestion5}

"""
        
        # 填充报告内容
        try:
            # 数据概述
            data_count = len(self.df)
            date_range = "未知"
            if '开奖日期' in self.df.columns:
                try:
                    min_date = self.df['开奖日期'].min()
                    max_date = self.df['开奖日期'].max()
                    date_range = f"{min_date} 至 {max_date}"
                except:
                    pass
            
            # 红球频率分析
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.df.columns:
                    red_balls.extend(self.df[col].tolist())
            
            red_counter = Counter(red_balls)
            top_red_balls = ", ".join([f"{ball}({count}次)" for ball, count in red_counter.most_common(5)])
            
            # 蓝球频率分析
            blue_counter = Counter()
            if '蓝球' in self.df.columns:
                blue_counter = Counter(self.df['蓝球'].tolist())
            top_blue_balls = ", ".join([f"{ball}({count}次)" for ball, count in blue_counter.most_common(3)])
            
            # 红球分区分析
            red_zones = {'小区(1-11)': 0, '中区(12-22)': 0, '大区(23-33)': 0}
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.df.columns:
                    for ball in self.df[col]:
                        try:
                            num = int(ball)
                            if 1 <= num <= 11:
                                red_zones['小区(1-11)'] += 1
                            elif 12 <= num <= 22:
                                red_zones['中区(12-22)'] += 1
                            elif 23 <= num <= 33:
                                red_zones['大区(23-33)'] += 1
                        except:
                            pass
            
            total_red = sum(red_zones.values())
            red_small_zone_percent = red_zones['小区(1-11)'] / total_red * 100 if total_red else 0
            red_middle_zone_percent = red_zones['中区(12-22)'] / total_red * 100 if total_red else 0
            red_large_zone_percent = red_zones['大区(23-33)'] / total_red * 100 if total_red else 0
            
            # 红球奇偶分析
            red_parity = {'奇数': 0, '偶数': 0}
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.df.columns:
                    for ball in self.df[col]:
                        try:
                            num = int(ball)
                            if num % 2 == 0:
                                red_parity['偶数'] += 1
                            else:
                                red_parity['奇数'] += 1
                        except:
                            pass
            
            total_red_parity = sum(red_parity.values())
            red_odd_percent = red_parity['奇数'] / total_red_parity * 100 if total_red_parity else 0
            red_even_percent = red_parity['偶数'] / total_red_parity * 100 if total_red_parity else 0
            
            # 蓝球分区分析
            blue_zones = {'前区(1-8)': 0, '后区(9-16)': 0}
            if '蓝球' in self.df.columns:
                for ball in self.df['蓝球']:
                    try:
                        num = int(ball)
                        if 1 <= num <= 8:
                            blue_zones['前区(1-8)'] += 1
                        elif 9 <= num <= 16:
                            blue_zones['后区(9-16)'] += 1
                    except:
                        pass
            
            total_blue = sum(blue_zones.values())
            blue_front_zone_percent = blue_zones['前区(1-8)'] / total_blue * 100 if total_blue else 0
            blue_back_zone_percent = blue_zones['后区(9-16)'] / total_blue * 100 if total_blue else 0
            
            # 蓝球奇偶分析
            blue_parity = {'奇数': 0, '偶数': 0}
            if '蓝球' in self.df.columns:
                for ball in self.df['蓝球']:
                    try:
                        num = int(ball)
                        if num % 2 == 0:
                            blue_parity['偶数'] += 1
                        else:
                            blue_parity['奇数'] += 1
                    except:
                        pass
            
            total_blue_parity = sum(blue_parity.values())
            blue_odd_percent = blue_parity['奇数'] / total_blue_parity * 100 if total_blue_parity else 0
            blue_even_percent = blue_parity['偶数'] / total_blue_parity * 100 if total_blue_parity else 0
            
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
                            pass
                
                red_balls.sort()
                consecutive_count = 0
                for i in range(len(red_balls) - 1):
                    if red_balls[i + 1] - red_balls[i] == 1:
                        consecutive_count += 1
                
                consecutive_counts.append(consecutive_count)
            
            consecutive_stats = Counter(consecutive_counts)
            consecutive_stats_text = "\n".join([f"- {count}个连号：出现{freq}次" for count, freq in sorted(consecutive_stats.items())])
            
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
                            pass
                
                if len(red_balls) == 6:
                    sum_values.append(sum(red_balls))
            
            sum_min = min(sum_values) if sum_values else 0
            sum_max = max(sum_values) if sum_values else 0
            sum_mean = np.mean(sum_values) if sum_values else 0
            sum_median = np.median(sum_values) if sum_values else 0
            sum_std = np.std(sum_values) if sum_values else 0
            
            # 分析结论
            red_ball_conclusion = "根据频率分析，红球号码分布较为均匀，但仍有部分号码出现频率较高"
            blue_ball_conclusion = "蓝球号码分布也较为均匀，前区和后区的比例接近"
            combination_conclusion = "红球连号情况较为常见，和值分布呈正态分布特征"
            time_series_conclusion = "销售额和奖池金额随时间有一定的波动，但整体趋势较为稳定"
            
            # 预测建议
            prediction_suggestion1 = "结合红球号码的频率分析，优先考虑历史上出现频率较高的号码"
            prediction_suggestion2 = "注意红球号码的区间分布，保持小区、中区、大区的合理比例"
            prediction_suggestion3 = "关注红球号码的奇偶比例，历史数据显示奇偶比接近"
            prediction_suggestion4 = "适当考虑红球的连号情况，1-2个连号是较为常见的组合"
            prediction_suggestion5 = "红球和值应在历史和值的合理范围内，过高或过低的和值出现概率较小"
            
            # 填充报告模板
            report_content = report_content.format(
                data_count=data_count,
                date_range=date_range,
                top_red_balls=top_red_balls,
                top_blue_balls=top_blue_balls,
                red_small_zone_percent=red_small_zone_percent,
                red_middle_zone_percent=red_middle_zone_percent,
                red_large_zone_percent=red_large_zone_percent,
                red_odd_percent=red_odd_percent,
                red_even_percent=red_even_percent,
                blue_front_zone_percent=blue_front_zone_percent,
                blue_back_zone_percent=blue_back_zone_percent,
                blue_odd_percent=blue_odd_percent,
                blue_even_percent=blue_even_percent,
                consecutive_stats=consecutive_stats_text,
                sum_min=sum_min,
                sum_max=sum_max,
                sum_mean=sum_mean,
                sum_median=sum_median,
                sum_std=sum_std,
                red_ball_conclusion=red_ball_conclusion,
                blue_ball_conclusion=blue_ball_conclusion,
                combination_conclusion=combination_conclusion,
                time_series_conclusion=time_series_conclusion,
                prediction_suggestion1=prediction_suggestion1,
                prediction_suggestion2=prediction_suggestion2,
                prediction_suggestion3=prediction_suggestion3,
                prediction_suggestion4=prediction_suggestion4,
                prediction_suggestion5=prediction_suggestion5
            )
            
            # 保存报告
            report_file = os.path.join(self.data_dir, 'analysis_report.md')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            print(f"分析报告已生成: {report_file}")
            
        except Exception as e:
            print(f"生成报告失败: {e}")
    
    def run_all_analysis(self):
        """运行所有分析"""
        print("开始全面分析双色球历史数据...")
        
        # 分析红球和蓝球的出现频率
        self.analyze_ball_frequency()
        
        # 分析号码的分布特征
        self.analyze_number_distribution()
        
        # 分析号码的模式和规律
        self.analyze_number_patterns()
        
        # 分析球号之间的关联性
        self.analyze_ball_correlations()
        
        # 分析时间序列特征
        self.analyze_time_series()
        
        # 生成分析报告
        self.generate_analysis_report()
        
        print("数据分析全部完成")

if __name__ == "__main__":
    # 查找最新的数据文件
    data_dir = "data"
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not data_files:
        print("未找到数据文件")
    else:
        # 按修改时间排序，选择最新的文件
        latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(data_dir, x)))[-1]
        data_file = os.path.join(data_dir, latest_file)
        
        print(f"使用数据文件: {data_file}")
        
        # 创建分析器并运行分析
        analyzer = ShuangseqiuAnalyzer(data_file)
        analyzer.run_all_analysis()
