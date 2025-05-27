#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球预测算法设计 (基于100期历史数据)
根据100期历史数据分析结果，设计优化的双色球预测算法
"""

import os
import pandas as pd
import numpy as np
import random
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("ssq_prediction.log")
    ]
)
logger = logging.getLogger(__name__)

# 配置matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class ShuangseqiuPredictor:
    def __init__(self, data_file, analysis_dir="analysis_results"):
        """初始化预测器"""
        self.data_file = data_file
        self.analysis_dir = analysis_dir
        self.output_dir = "prediction_results"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载数据
        self.df = pd.read_csv(data_file)
        logger.info(f"成功加载数据，共 {len(self.df)} 条记录")
        
        # 数据预处理
        self.preprocess_data()
        
        # 加载分析结果
        self.load_analysis_results()
        
        # 初始化预测参数
        self.initialize_parameters()
    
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
        
        logger.info("数据预处理完成")
    
    def load_analysis_results(self):
        """加载分析结果"""
        try:
            # 加载红球频率
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            if os.path.exists(red_freq_file):
                self.red_freq = pd.read_csv(red_freq_file)
                logger.info("成功加载红球频率数据")
            else:
                logger.warning("红球频率数据文件不存在")
                self.red_freq = None
            
            # 加载蓝球频率
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            if os.path.exists(blue_freq_file):
                self.blue_freq = pd.read_csv(blue_freq_file)
                logger.info("成功加载蓝球频率数据")
            else:
                logger.warning("蓝球频率数据文件不存在")
                self.blue_freq = None
            
            # 加载号码分布
            dist_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            if os.path.exists(dist_file):
                self.dist = pd.read_csv(dist_file)
                logger.info("成功加载号码分布数据")
            else:
                logger.warning("号码分布数据文件不存在")
                self.dist = None
            
            # 加载连号数据
            consecutive_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            if os.path.exists(consecutive_file):
                self.consecutive = pd.read_csv(consecutive_file)
                logger.info("成功加载连号数据")
            else:
                logger.warning("连号数据文件不存在")
                self.consecutive = None
            
            # 加载和值统计
            sum_stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            if os.path.exists(sum_stats_file):
                self.sum_stats = pd.read_csv(sum_stats_file)
                logger.info("成功加载和值统计数据")
            else:
                logger.warning("和值统计数据文件不存在")
                self.sum_stats = None
            
            # 加载红球相关性
            red_corr_file = os.path.join(self.analysis_dir, 'red_ball_correlations.csv')
            if os.path.exists(red_corr_file):
                self.red_corr = pd.read_csv(red_corr_file, index_col=0)
                logger.info("成功加载红球相关性数据")
            else:
                logger.warning("红球相关性数据文件不存在")
                self.red_corr = None
            
            # 加载红蓝球相关性
            red_blue_corr_file = os.path.join(self.analysis_dir, 'red_blue_correlations.csv')
            if os.path.exists(red_blue_corr_file):
                self.red_blue_corr = pd.read_csv(red_blue_corr_file, index_col=0)
                logger.info("成功加载红蓝球相关性数据")
            else:
                logger.warning("红蓝球相关性数据文件不存在")
                self.red_blue_corr = None
            
            logger.info("分析结果加载完成")
        except Exception as e:
            logger.error(f"加载分析结果时出错: {e}")
    
    def initialize_parameters(self):
        """初始化预测参数"""
        # 红球参数
        self.red_balls_range = list(range(1, 34))  # 红球范围1-33
        self.red_balls_count = 6  # 需要选择6个红球
        
        # 蓝球参数
        self.blue_balls_range = list(range(1, 17))  # 蓝球范围1-16
        self.blue_balls_count = 1  # 需要选择1个蓝球
        
        # 从分析结果中获取红球分区权重
        if self.dist is not None:
            small_zone = self.dist[self.dist['类型'] == '红球小区']['百分比'].values[0] / 100 if '红球小区' in self.dist['类型'].values else 0.35
            middle_zone = self.dist[self.dist['类型'] == '红球中区']['百分比'].values[0] / 100 if '红球中区' in self.dist['类型'].values else 0.33
            large_zone = self.dist[self.dist['类型'] == '红球大区']['百分比'].values[0] / 100 if '红球大区' in self.dist['类型'].values else 0.32
            
            self.red_zone_weights = {
                'small': small_zone,  # 小区(1-11)权重
                'middle': middle_zone,  # 中区(12-22)权重
                'large': large_zone   # 大区(23-33)权重
            }
        else:
            # 默认权重
            self.red_zone_weights = {
                'small': 0.35,  # 小区(1-11)权重
                'middle': 0.33,  # 中区(12-22)权重
                'large': 0.32   # 大区(23-33)权重
            }
        
        # 从分析结果中获取红球奇偶权重
        if self.dist is not None:
            odd = self.dist[self.dist['类型'] == '红球奇数']['百分比'].values[0] / 100 if '红球奇数' in self.dist['类型'].values else 0.52
            even = self.dist[self.dist['类型'] == '红球偶数']['百分比'].values[0] / 100 if '红球偶数' in self.dist['类型'].values else 0.48
            
            self.red_parity_weights = {
                'odd': odd,  # 奇数权重
                'even': even  # 偶数权重
            }
        else:
            # 默认权重
            self.red_parity_weights = {
                'odd': 0.52,  # 奇数权重
                'even': 0.48  # 偶数权重
            }
        
        # 从分析结果中获取蓝球分区权重
        if self.dist is not None:
            front = self.dist[self.dist['类型'] == '蓝球前区']['百分比'].values[0] / 100 if '蓝球前区' in self.dist['类型'].values else 0.40
            back = self.dist[self.dist['类型'] == '蓝球后区']['百分比'].values[0] / 100 if '蓝球后区' in self.dist['类型'].values else 0.60
            
            self.blue_zone_weights = {
                'front': front,  # 前区(1-8)权重
                'back': back    # 后区(9-16)权重
            }
        else:
            # 默认权重
            self.blue_zone_weights = {
                'front': 0.40,  # 前区(1-8)权重
                'back': 0.60    # 后区(9-16)权重
            }
        
        # 从分析结果中获取蓝球奇偶权重
        if self.dist is not None:
            odd = self.dist[self.dist['类型'] == '蓝球奇数']['百分比'].values[0] / 100 if '蓝球奇数' in self.dist['类型'].values else 0.53
            even = self.dist[self.dist['类型'] == '蓝球偶数']['百分比'].values[0] / 100 if '蓝球偶数' in self.dist['类型'].values else 0.47
            
            self.blue_parity_weights = {
                'odd': odd,  # 奇数权重
                'even': even  # 偶数权重
            }
        else:
            # 默认权重
            self.blue_parity_weights = {
                'odd': 0.53,  # 奇数权重
                'even': 0.47  # 偶数权重
            }
        
        # 从分析结果中获取连号权重
        if self.consecutive is not None:
            total = self.consecutive['出现次数'].sum()
            self.consecutive_weights = {}
            for _, row in self.consecutive.iterrows():
                self.consecutive_weights[row['连号数量']] = row['出现次数'] / total if total > 0 else 0.25
        else:
            # 默认连号权重
            self.consecutive_weights = {
                0: 0.33,  # 0个连号的权重
                1: 0.45,  # 1个连号的权重
                2: 0.21,  # 2个连号的权重
                3: 0.01   # 3个连号的权重
            }
        
        # 从分析结果中获取和值参数
        if self.sum_stats is not None:
            min_val = self.sum_stats[self.sum_stats['统计量'] == '最小值']['值'].values[0] if '最小值' in self.sum_stats['统计量'].values else 41
            max_val = self.sum_stats[self.sum_stats['统计量'] == '最大值']['值'].values[0] if '最大值' in self.sum_stats['统计量'].values else 140
            mean_val = self.sum_stats[self.sum_stats['统计量'] == '平均值']['值'].values[0] if '平均值' in self.sum_stats['统计量'].values else 100
            std_val = self.sum_stats[self.sum_stats['统计量'] == '标准差']['值'].values[0] if '标准差' in self.sum_stats['统计量'].values else 20
            
            self.sum_range = (min_val, max_val)  # 和值范围
            self.sum_mean = mean_val  # 和值均值
            self.sum_std = std_val  # 和值标准差
        else:
            # 默认和值参数
            self.sum_range = (41, 140)  # 和值范围
            self.sum_mean = 100  # 和值均值
            self.sum_std = 20  # 和值标准差
        
        logger.info("预测参数初始化完成")
        logger.info(f"红球区间权重: {self.red_zone_weights}")
        logger.info(f"红球奇偶权重: {self.red_parity_weights}")
        logger.info(f"蓝球区间权重: {self.blue_zone_weights}")
        logger.info(f"蓝球奇偶权重: {self.blue_parity_weights}")
        logger.info(f"连号权重: {self.consecutive_weights}")
        logger.info(f"和值范围: {self.sum_range}, 均值: {self.sum_mean}, 标准差: {self.sum_std}")
    
    def calculate_ball_weights(self):
        """计算球号权重"""
        # 计算红球权重
        self.red_weights = {}
        
        # 基于频率的权重
        if self.red_freq is not None:
            total_freq = self.red_freq['出现次数'].sum()
            freq_weights = {row['红球号码']: row['出现次数'] / total_freq for _, row in self.red_freq.iterrows()} if total_freq > 0 else {i: 1/33 for i in range(1, 34)}
        else:
            # 如果没有频率数据，使用均匀分布
            freq_weights = {i: 1/33 for i in range(1, 34)}
        
        # 计算综合权重
        for ball in range(1, 34):
            # 基础权重（频率）
            freq_weight = freq_weights.get(ball, 1/33)
            
            # 分区权重
            if 1 <= ball <= 11:
                zone_weight = self.red_zone_weights['small']
            elif 12 <= ball <= 22:
                zone_weight = self.red_zone_weights['middle']
            else:
                zone_weight = self.red_zone_weights['large']
            
            # 奇偶权重
            parity_weight = self.red_parity_weights['odd'] if ball % 2 == 1 else self.red_parity_weights['even']
            
            # 热号冷号调整
            if self.red_freq is not None:
                ball_freq = self.red_freq[self.red_freq['红球号码'] == ball]['出现次数'].values[0] if ball in self.red_freq['红球号码'].values else 0
                max_freq = self.red_freq['出现次数'].max()
                min_freq = self.red_freq['出现次数'].min()
                freq_range = max_freq - min_freq if max_freq > min_freq else 1
                
                # 热号加权，冷号降权，但保持一定的随机性
                hot_cold_factor = 0.5 + 0.5 * (ball_freq - min_freq) / freq_range if freq_range > 0 else 0.5
            else:
                hot_cold_factor = 0.5
            
            # 综合权重
            self.red_weights[ball] = 0.4 * freq_weight + 0.2 * zone_weight + 0.1 * parity_weight + 0.3 * hot_cold_factor
        
        # 计算蓝球权重
        self.blue_weights = {}
        
        # 基于频率的权重
        if self.blue_freq is not None:
            total_freq = self.blue_freq['出现次数'].sum()
            freq_weights = {row['蓝球号码']: row['出现次数'] / total_freq for _, row in self.blue_freq.iterrows()} if total_freq > 0 else {i: 1/16 for i in range(1, 17)}
        else:
            # 如果没有频率数据，使用均匀分布
            freq_weights = {i: 1/16 for i in range(1, 17)}
        
        # 计算综合权重
        for ball in range(1, 17):
            # 基础权重（频率）
            freq_weight = freq_weights.get(ball, 1/16)
            
            # 分区权重
            if 1 <= ball <= 8:
                zone_weight = self.blue_zone_weights['front']
            else:
                zone_weight = self.blue_zone_weights['back']
            
            # 奇偶权重
            parity_weight = self.blue_parity_weights['odd'] if ball % 2 == 1 else self.blue_parity_weights['even']
            
            # 热号冷号调整
            if self.blue_freq is not None:
                ball_freq = self.blue_freq[self.blue_freq['蓝球号码'] == ball]['出现次数'].values[0] if ball in self.blue_freq['蓝球号码'].values else 0
                max_freq = self.blue_freq['出现次数'].max()
                min_freq = self.blue_freq['出现次数'].min()
                freq_range = max_freq - min_freq if max_freq > min_freq else 1
                
                # 热号加权，冷号降权，但保持一定的随机性
                hot_cold_factor = 0.5 + 0.5 * (ball_freq - min_freq) / freq_range if freq_range > 0 else 0.5
            else:
                hot_cold_factor = 0.5
            
            # 综合权重
            self.blue_weights[ball] = 0.4 * freq_weight + 0.2 * zone_weight + 0.1 * parity_weight + 0.3 * hot_cold_factor
        
        logger.info("球号权重计算完成")
    
    def check_consecutive_numbers(self, numbers):
        """检查连号数量"""
        numbers = sorted(numbers)
        consecutive_count = 0
        for i in range(len(numbers) - 1):
            if numbers[i + 1] - numbers[i] == 1:
                consecutive_count += 1
        return consecutive_count
    
    def check_sum_value(self, numbers):
        """检查和值"""
        return sum(numbers)
    
    def check_zone_distribution(self, numbers):
        """检查区间分布"""
        small_count = sum(1 for ball in numbers if 1 <= ball <= 11)
        middle_count = sum(1 for ball in numbers if 12 <= ball <= 22)
        large_count = sum(1 for ball in numbers if 23 <= ball <= 33)
        
        return {
            'small': small_count / len(numbers),
            'middle': middle_count / len(numbers),
            'large': large_count / len(numbers)
        }
    
    def check_parity_distribution(self, numbers):
        """检查奇偶分布"""
        odd_count = sum(1 for ball in numbers if ball % 2 == 1)
        even_count = sum(1 for ball in numbers if ball % 2 == 0)
        
        return {
            'odd': odd_count / len(numbers),
            'even': even_count / len(numbers)
        }
    
    def predict_frequency_based(self, num_predictions=5):
        """基于频率的预测方法"""
        logger.info("执行基于频率的预测...")
        
        # 计算球号权重
        self.calculate_ball_weights()
        
        predictions = []
        for _ in range(num_predictions):
            # 按权重随机选择红球
            red_balls = []
            available_red = list(range(1, 34))
            
            for _ in range(self.red_balls_count):
                weights = [self.red_weights[ball] for ball in available_red]
                total_weight = sum(weights)
                normalized_weights = [w / total_weight for w in weights]
                
                chosen = np.random.choice(available_red, p=normalized_weights)
                red_balls.append(chosen)
                available_red.remove(chosen)
            
            # 按权重随机选择蓝球
            blue_weights = [self.blue_weights[ball] for ball in range(1, 17)]
            total_blue_weight = sum(blue_weights)
            normalized_blue_weights = [w / total_blue_weight for w in blue_weights]
            
            blue_ball = np.random.choice(range(1, 17), p=normalized_blue_weights)
            
            # 添加预测结果
            predictions.append({
                '红球': sorted(red_balls),
                '蓝球': blue_ball
            })
        
        return predictions
    
    def predict_pattern_based(self, num_predictions=5):
        """基于模式的预测方法"""
        logger.info("执行基于模式的预测...")
        
        predictions = []
        for _ in range(num_predictions):
            valid_combination = False
            
            while not valid_combination:
                # 随机选择连号数量
                consecutive_items = list(self.consecutive_weights.items())
                consecutive_values = [item[0] for item in consecutive_items]
                consecutive_weights = [item[1] for item in consecutive_items]
                
                target_consecutive = np.random.choice(consecutive_values, p=consecutive_weights)
                
                # 生成符合连号要求的红球组合
                red_balls = []
                max_attempts = 100
                attempts = 0
                
                while len(red_balls) < self.red_balls_count and attempts < max_attempts:
                    attempts += 1
                    red_balls = []
                    
                    # 如果需要连号
                    if target_consecutive > 0:
                        # 随机选择连号起点
                        start_point = random.randint(1, 33 - target_consecutive)
                        consecutive_sequence = list(range(start_point, start_point + target_consecutive + 1))
                        red_balls.extend(consecutive_sequence)
                    
                    # 补充剩余的红球
                    remaining_count = self.red_balls_count - len(red_balls)
                    available_red = [ball for ball in range(1, 34) if ball not in red_balls]
                    
                    if remaining_count > 0 and available_red:
                        additional_red = random.sample(available_red, min(remaining_count, len(available_red)))
                        red_balls.extend(additional_red)
                    
                    # 确保红球数量正确
                    if len(red_balls) > self.red_balls_count:
                        red_balls = random.sample(red_balls, self.red_balls_count)
                    
                    # 检查连号数量
                    actual_consecutive = self.check_consecutive_numbers(red_balls)
                    
                    # 检查和值
                    sum_value = self.check_sum_value(red_balls)
                    
                    # 检查区间分布
                    zone_dist = self.check_zone_distribution(red_balls)
                    
                    # 检查奇偶分布
                    parity_dist = self.check_parity_distribution(red_balls)
                    
                    # 验证是否符合要求
                    if (actual_consecutive == target_consecutive and 
                        self.sum_range[0] <= sum_value <= self.sum_range[1] and
                        abs(zone_dist['small'] - self.red_zone_weights['small']) < 0.2 and
                        abs(zone_dist['middle'] - self.red_zone_weights['middle']) < 0.2 and
                        abs(zone_dist['large'] - self.red_zone_weights['large']) < 0.2 and
                        abs(parity_dist['odd'] - self.red_parity_weights['odd']) < 0.2):
                        valid_combination = True
                        break
                
                if valid_combination:
                    # 随机选择蓝球
                    if self.blue_freq is not None:
                        # 按频率选择蓝球
                        blue_weights = [self.blue_freq[self.blue_freq['蓝球号码'] == ball]['出现次数'].values[0] 
                                      if ball in self.blue_freq['蓝球号码'].values else 1 
                                      for ball in range(1, 17)]
                        total_weight = sum(blue_weights)
                        normalized_weights = [w / total_weight for w in blue_weights]
                        blue_ball = np.random.choice(range(1, 17), p=normalized_weights)
                    else:
                        blue_ball = random.randint(1, 16)
                    
                    # 添加预测结果
                    predictions.append({
                        '红球': sorted(red_balls),
                        '蓝球': blue_ball
                    })
            
            # 如果多次尝试后仍未找到符合要求的组合，放宽条件
            if not valid_combination:
                red_balls = random.sample(range(1, 34), self.red_balls_count)
                blue_ball = random.randint(1, 16)
                
                predictions.append({
                    '红球': sorted(red_balls),
                    '蓝球': blue_ball
                })
        
        return predictions
    
    def predict_hybrid(self, num_predictions=5):
        """混合预测方法"""
        logger.info("执行混合预测...")
        
        # 计算球号权重
        self.calculate_ball_weights()
        
        predictions = []
        for _ in range(num_predictions):
            valid_combination = False
            max_attempts = 100
            attempts = 0
            
            while not valid_combination and attempts < max_attempts:
                attempts += 1
                
                # 随机选择连号数量
                consecutive_items = list(self.consecutive_weights.items())
                consecutive_values = [item[0] for item in consecutive_items]
                consecutive_weights = [item[1] for item in consecutive_items]
                
                target_consecutive = np.random.choice(consecutive_values, p=consecutive_weights)
                
                # 生成候选红球
                red_candidates = []
                
                # 如果需要连号
                if target_consecutive > 0:
                    # 按权重选择连号起点
                    available_starts = list(range(1, 34 - target_consecutive))
                    start_weights = [self.red_weights[ball] for ball in available_starts]
                    total_weight = sum(start_weights)
                    normalized_weights = [w / total_weight for w in start_weights]
                    
                    start_point = np.random.choice(available_starts, p=normalized_weights)
                    consecutive_sequence = list(range(start_point, start_point + target_consecutive + 1))
                    red_candidates.extend(consecutive_sequence)
                
                # 按权重补充剩余的红球
                remaining_count = self.red_balls_count - len(red_candidates)
                available_red = [ball for ball in range(1, 34) if ball not in red_candidates]
                
                if remaining_count > 0 and available_red:
                    weights = [self.red_weights[ball] for ball in available_red]
                    total_weight = sum(weights)
                    normalized_weights = [w / total_weight for w in weights]
                    
                    # 一次性选择剩余的球
                    additional_indices = np.random.choice(
                        range(len(available_red)), 
                        size=remaining_count, 
                        replace=False, 
                        p=normalized_weights
                    )
                    additional_red = [available_red[i] for i in additional_indices]
                    red_candidates.extend(additional_red)
                
                # 确保红球数量正确
                if len(red_candidates) > self.red_balls_count:
                    weights = [self.red_weights[ball] for ball in red_candidates]
                    total_weight = sum(weights)
                    normalized_weights = [w / total_weight for w in weights]
                    
                    red_candidates = list(np.random.choice(
                        red_candidates, 
                        size=self.red_balls_count, 
                        replace=False, 
                        p=normalized_weights
                    ))
                
                # 检查连号数量
                actual_consecutive = self.check_consecutive_numbers(red_candidates)
                
                # 检查和值
                sum_value = self.check_sum_value(red_candidates)
                
                # 检查区间分布
                zone_dist = self.check_zone_distribution(red_candidates)
                
                # 检查奇偶分布
                parity_dist = self.check_parity_distribution(red_candidates)
                
                # 验证是否符合要求
                if (actual_consecutive == target_consecutive and 
                    self.sum_range[0] <= sum_value <= self.sum_range[1] and
                    abs(zone_dist['small'] - self.red_zone_weights['small']) < 0.2 and
                    abs(zone_dist['middle'] - self.red_zone_weights['middle']) < 0.2 and
                    abs(zone_dist['large'] - self.red_zone_weights['large']) < 0.2 and
                    abs(parity_dist['odd'] - self.red_parity_weights['odd']) < 0.2):
                    
                    # 按权重选择蓝球
                    blue_weights = [self.blue_weights[ball] for ball in range(1, 17)]
                    total_blue_weight = sum(blue_weights)
                    normalized_blue_weights = [w / total_blue_weight for w in blue_weights]
                    
                    blue_ball = np.random.choice(range(1, 17), p=normalized_blue_weights)
                    
                    # 添加预测结果
                    predictions.append({
                        '红球': sorted(red_candidates),
                        '蓝球': blue_ball
                    })
                    
                    valid_combination = True
            
            # 如果多次尝试后仍未找到符合要求的组合，放宽条件
            if not valid_combination:
                # 按权重随机选择红球
                red_balls = []
                available_red = list(range(1, 34))
                
                for _ in range(self.red_balls_count):
                    weights = [self.red_weights[ball] for ball in available_red]
                    total_weight = sum(weights)
                    normalized_weights = [w / total_weight for w in weights]
                    
                    chosen = np.random.choice(available_red, p=normalized_weights)
                    red_balls.append(chosen)
                    available_red.remove(chosen)
                
                # 按权重随机选择蓝球
                blue_weights = [self.blue_weights[ball] for ball in range(1, 17)]
                total_blue_weight = sum(blue_weights)
                normalized_blue_weights = [w / total_blue_weight for w in blue_weights]
                
                blue_ball = np.random.choice(range(1, 17), p=normalized_blue_weights)
                
                # 添加预测结果
                predictions.append({
                    '红球': sorted(red_balls),
                    '蓝球': blue_ball
                })
        
        return predictions
    
    def predict_machine_learning(self, num_predictions=5):
        """基于机器学习的预测方法"""
        logger.info("执行基于机器学习的预测...")
        
        # 提取特征
        features = []
        red_targets = []
        blue_targets = []
        
        for i in range(len(self.df) - 1):
            # 使用当前期作为特征
            current_row = self.df.iloc[i]
            
            # 提取红球
            current_red = []
            for j in range(1, 7):
                col = f'红球{j}'
                if col in current_row:
                    try:
                        current_red.append(int(current_row[col]))
                    except:
                        current_red.append(0)
            
            # 提取蓝球
            current_blue = 0
            if '蓝球' in current_row:
                try:
                    current_blue = int(current_row['蓝球'])
                except:
                    pass
            
            # 计算特征
            feature = current_red + [current_blue]
            features.append(feature)
            
            # 使用下一期作为目标
            next_row = self.df.iloc[i + 1]
            
            # 提取红球目标
            next_red = []
            for j in range(1, 7):
                col = f'红球{j}'
                if col in next_row:
                    try:
                        next_red.append(int(next_row[col]))
                    except:
                        next_red.append(0)
            
            # 提取蓝球目标
            next_blue = 0
            if '蓝球' in next_row:
                try:
                    next_blue = int(next_row['蓝球'])
                except:
                    pass
            
            red_targets.append(next_red)
            blue_targets.append(next_blue)
        
        # 如果数据量太少，无法进行机器学习
        if len(features) < 10:
            logger.warning("数据量不足，无法进行机器学习预测")
            return self.predict_hybrid(num_predictions)
        
        # 简单的机器学习模型：使用最近邻方法
        predictions = []
        
        # 获取最后一期数据作为预测输入
        last_row = self.df.iloc[-1]
        
        # 提取红球
        last_red = []
        for j in range(1, 7):
            col = f'红球{j}'
            if col in last_row:
                try:
                    last_red.append(int(last_row[col]))
                except:
                    last_red.append(0)
        
        # 提取蓝球
        last_blue = 0
        if '蓝球' in last_row:
            try:
                last_blue = int(last_row['蓝球'])
            except:
                pass
        
        # 计算特征
        last_feature = last_red + [last_blue]
        
        # 计算与历史数据的距离
        distances = []
        for i, feature in enumerate(features):
            # 欧氏距离
            distance = np.sqrt(sum((np.array(feature) - np.array(last_feature)) ** 2))
            distances.append((i, distance))
        
        # 按距离排序
        distances.sort(key=lambda x: x[1])
        
        # 选择最近的几个样本
        k = min(5, len(distances))
        nearest_indices = [distances[i][0] for i in range(k)]
        
        # 基于最近邻的预测
        for _ in range(num_predictions):
            # 随机选择一个最近邻
            idx = random.choice(nearest_indices)
            
            # 获取对应的目标值
            pred_red = red_targets[idx]
            pred_blue = blue_targets[idx]
            
            # 添加一些随机性
            if random.random() < 0.3:  # 30%的概率替换一个红球
                replace_idx = random.randint(0, 5)
                new_ball = random.randint(1, 33)
                while new_ball in pred_red:
                    new_ball = random.randint(1, 33)
                pred_red[replace_idx] = new_ball
            
            if random.random() < 0.3:  # 30%的概率替换蓝球
                pred_blue = random.randint(1, 16)
            
            # 添加预测结果
            predictions.append({
                '红球': sorted(pred_red),
                '蓝球': pred_blue
            })
        
        return predictions
    
    def predict_correlation_based(self, num_predictions=5):
        """基于相关性的预测方法"""
        logger.info("执行基于相关性的预测...")
        
        # 如果没有相关性数据，使用混合预测
        if self.red_corr is None:
            logger.warning("缺少相关性数据，使用混合预测代替")
            return self.predict_hybrid(num_predictions)
        
        # 计算球号权重
        self.calculate_ball_weights()
        
        predictions = []
        for _ in range(num_predictions):
            # 首先选择一个红球作为起点
            weights = [self.red_weights[ball] for ball in range(1, 34)]
            total_weight = sum(weights)
            normalized_weights = [w / total_weight for w in weights]
            
            first_ball = np.random.choice(range(1, 34), p=normalized_weights)
            red_balls = [first_ball]
            
            # 基于相关性选择剩余的红球
            for _ in range(self.red_balls_count - 1):
                available_red = [ball for ball in range(1, 34) if ball not in red_balls]
                
                # 计算每个可选球与已选球的相关性
                correlation_scores = []
                
                for ball in available_red:
                    # 计算与已选球的平均相关性
                    correlations = []
                    for selected_ball in red_balls:
                        # 获取相关性
                        col1 = f'红球{(selected_ball-1)%6+1}'
                        col2 = f'红球{(ball-1)%6+1}'
                        
                        if col1 in self.red_corr.columns and col2 in self.red_corr.columns:
                            corr = self.red_corr.loc[col1, col2]
                            correlations.append(abs(corr))  # 使用相关性的绝对值
                    
                    avg_corr = np.mean(correlations) if correlations else 0
                    correlation_scores.append((ball, avg_corr))
                
                # 根据相关性和频率权重选择下一个球
                ball_weights = []
                for ball, corr in correlation_scores:
                    # 相关性权重：优先选择与已选球相关性较低的球，以增加多样性
                    corr_weight = 1 - corr  # 相关性越低，权重越高
                    
                    # 频率权重
                    freq_weight = self.red_weights[ball]
                    
                    # 综合权重
                    combined_weight = 0.7 * corr_weight + 0.3 * freq_weight
                    ball_weights.append(combined_weight)
                
                # 归一化权重
                total_weight = sum(ball_weights)
                normalized_weights = [w / total_weight for w in ball_weights]
                
                # 选择下一个球
                next_ball_idx = np.random.choice(range(len(available_red)), p=normalized_weights)
                next_ball = available_red[next_ball_idx]
                red_balls.append(next_ball)
            
            # 检查和值
            sum_value = self.check_sum_value(red_balls)
            
            # 如果和值不在合理范围内，重新选择
            if not (self.sum_range[0] <= sum_value <= self.sum_range[1]):
                # 使用混合预测方法生成一组
                hybrid_pred = self.predict_hybrid(1)[0]
                red_balls = hybrid_pred['红球']
                blue_ball = hybrid_pred['蓝球']
            else:
                # 选择蓝球
                if self.red_blue_corr is not None:
                    # 基于红蓝球相关性选择蓝球
                    blue_scores = []
                    
                    for blue_ball in range(1, 17):
                        # 计算与已选红球的平均相关性
                        correlations = []
                        for red_ball in red_balls:
                            col1 = f'红球{(red_ball-1)%6+1}'
                            
                            if col1 in self.red_blue_corr.columns and '蓝球' in self.red_blue_corr.columns:
                                corr = self.red_blue_corr.loc[col1, '蓝球']
                                correlations.append(abs(corr))
                        
                        avg_corr = np.mean(correlations) if correlations else 0
                        
                        # 频率权重
                        freq_weight = self.blue_weights[blue_ball]
                        
                        # 综合权重：相关性较高的蓝球权重更高
                        combined_weight = 0.3 * avg_corr + 0.7 * freq_weight
                        blue_scores.append(combined_weight)
                    
                    # 归一化权重
                    total_weight = sum(blue_scores)
                    normalized_weights = [w / total_weight for w in blue_scores]
                    
                    # 选择蓝球
                    blue_ball = np.random.choice(range(1, 17), p=normalized_weights)
                else:
                    # 按权重随机选择蓝球
                    blue_weights = [self.blue_weights[ball] for ball in range(1, 17)]
                    total_blue_weight = sum(blue_weights)
                    normalized_blue_weights = [w / total_blue_weight for w in blue_weights]
                    
                    blue_ball = np.random.choice(range(1, 17), p=normalized_blue_weights)
            
            # 添加预测结果
            predictions.append({
                '红球': sorted(red_balls),
                '蓝球': blue_ball
            })
        
        return predictions
    
    def predict_ensemble(self, num_predictions=5):
        """集成预测方法"""
        logger.info("执行集成预测...")
        
        # 使用各种方法生成预测
        freq_predictions = self.predict_frequency_based(num_predictions)
        pattern_predictions = self.predict_pattern_based(num_predictions)
        hybrid_predictions = self.predict_hybrid(num_predictions)
        ml_predictions = self.predict_machine_learning(num_predictions)
        corr_predictions = self.predict_correlation_based(num_predictions)
        
        # 合并所有预测结果
        all_predictions = freq_predictions + pattern_predictions + hybrid_predictions + ml_predictions + corr_predictions
        
        # 统计每种组合出现的次数
        combination_counts = {}
        for pred in all_predictions:
            red_key = tuple(pred['红球'])
            blue_key = pred['蓝球']
            key = (red_key, blue_key)
            
            if key in combination_counts:
                combination_counts[key] += 1
            else:
                combination_counts[key] = 1
        
        # 按出现次数排序
        sorted_combinations = sorted(combination_counts.items(), key=lambda x: x[1], reverse=True)
        
        # 选择出现次数最多的组合
        top_combinations = sorted_combinations[:num_predictions]
        
        # 如果不足num_predictions个唯一组合，补充随机组合
        if len(top_combinations) < num_predictions:
            remaining = num_predictions - len(top_combinations)
            random_indices = np.random.choice(len(all_predictions), size=remaining, replace=False)
            for idx in random_indices:
                pred = all_predictions[idx]
                red_key = tuple(pred['红球'])
                blue_key = pred['蓝球']
                key = (red_key, blue_key)
                
                if key not in [comb[0] for comb in top_combinations]:
                    top_combinations.append((key, 1))
        
        # 转换为预测结果格式
        predictions = []
        for (red_key, blue_key), count in top_combinations[:num_predictions]:
            predictions.append({
                '红球': list(red_key),
                '蓝球': blue_key,
                '权重': count / len(all_predictions)  # 计算权重
            })
        
        return predictions
    
    def generate_predictions(self, num_predictions=5):
        """生成预测结果"""
        logger.info(f"开始生成 {num_predictions} 组双色球预测...")
        
        # 使用不同的预测方法
        freq_predictions = self.predict_frequency_based(num_predictions)
        pattern_predictions = self.predict_pattern_based(num_predictions)
        hybrid_predictions = self.predict_hybrid(num_predictions)
        ml_predictions = self.predict_machine_learning(num_predictions)
        corr_predictions = self.predict_correlation_based(num_predictions)
        ensemble_predictions = self.predict_ensemble(num_predictions)
        
        # 合并预测结果
        all_predictions = {
            '基于频率的预测': freq_predictions,
            '基于模式的预测': pattern_predictions,
            '混合预测': hybrid_predictions,
            '基于机器学习的预测': ml_predictions,
            '基于相关性的预测': corr_predictions,
            '集成预测': ensemble_predictions
        }
        
        # 保存预测结果
        self.save_predictions(all_predictions)
        
        # 返回集成预测结果作为最终推荐
        return ensemble_predictions
    
    def save_predictions(self, all_predictions):
        """保存预测结果"""
        # 创建预测结果目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 保存为CSV文件
        for method, predictions in all_predictions.items():
            rows = []
            for i, pred in enumerate(predictions):
                red_balls = pred['红球']
                blue_ball = pred['蓝球']
                
                row = {
                    '预测编号': i + 1,
                    '红球1': str(red_balls[0]).zfill(2),
                    '红球2': str(red_balls[1]).zfill(2),
                    '红球3': str(red_balls[2]).zfill(2),
                    '红球4': str(red_balls[3]).zfill(2),
                    '红球5': str(red_balls[4]).zfill(2),
                    '红球6': str(red_balls[5]).zfill(2),
                    '蓝球': str(blue_ball).zfill(2)
                }
                
                # 添加权重信息（如果有）
                if '权重' in pred:
                    row['权重'] = f"{pred['权重']:.2f}"
                
                rows.append(row)
            
            # 保存为CSV
            method_name = method.replace(' ', '_').replace('的', '')
            df = pd.DataFrame(rows)
            csv_file = os.path.join(self.output_dir, f"{method_name}.csv")
            df.to_csv(csv_file, index=False)
            logger.info(f"预测结果已保存至: {csv_file}")
        
        # 生成预测报告
        self.generate_prediction_report(all_predictions)
    
    def generate_prediction_report(self, all_predictions):
        """生成预测报告"""
        # 获取当前时间
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 格式化预测结果
        freq_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于频率的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            freq_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        pattern_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于模式的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            pattern_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        hybrid_predictions_text = ""
        for i, pred in enumerate(all_predictions['混合预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            hybrid_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        ml_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于机器学习的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            ml_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        corr_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于相关性的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            corr_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        ensemble_predictions_text = ""
        for i, pred in enumerate(all_predictions['集成预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            weight = f"(权重: {pred['权重']:.2f})" if '权重' in pred else ""
            ensemble_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball} {weight}\n"
        
        # 分析预测结果
        all_red_balls = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                all_red_balls.extend(pred['红球'])
        
        red_counter = Counter(all_red_balls)
        top_red = red_counter.most_common(5)
        bottom_red = red_counter.most_common()[:-6:-1]
        
        distribution_analysis = f"在所有预测结果中，出现频率最高的红球号码为: {', '.join([f'{ball[0]}({ball[1]}次)' for ball in top_red])}\n"
        distribution_analysis += f"出现频率最低的红球号码为: {', '.join([f'{ball[0]}({ball[1]}次)' for ball in bottom_red])}\n"
        
        # 和值分析
        sum_values = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                sum_values.append(sum(pred['红球']))
        
        sum_analysis = f"预测结果的红球和值范围: {min(sum_values)} - {max(sum_values)}\n"
        sum_analysis += f"平均和值: {np.mean(sum_values):.2f}\n"
        sum_analysis += f"和值分布: {Counter([sum_value // 10 * 10 for sum_value in sum_values])}\n"
        
        # 连号分析
        consecutive_counts = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                consecutive_counts.append(self.check_consecutive_numbers(pred['红球']))
        
        consecutive_counter = Counter(consecutive_counts)
        consecutive_analysis = "预测结果中连号情况统计:\n"
        for count, freq in sorted(consecutive_counter.items()):
            consecutive_analysis += f"{count}个连号: {freq}次 ({freq/len(consecutive_counts):.2%})\n"
        
        # 奇偶分析
        odd_counts = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                odd_count = sum(1 for ball in pred['红球'] if ball % 2 == 1)
                odd_counts.append(odd_count)
        
        odd_counter = Counter(odd_counts)
        parity_analysis = "预测结果中奇偶比例统计:\n"
        for count, freq in sorted(odd_counter.items()):
            parity_analysis += f"{count}个奇数 + {6-count}个偶数: {freq}次 ({freq/len(odd_counts):.2%})\n"
        
        # 准备报告中需要的数据
        sample_count = len(self.df)
        red_small_zone = f"{self.red_zone_weights['small']:.2%}"
        red_middle_zone = f"{self.red_zone_weights['middle']:.2%}"
        red_large_zone = f"{self.red_zone_weights['large']:.2%}"
        red_odd_pct = f"{self.red_parity_weights['odd']:.2%}"
        red_even_pct = f"{self.red_parity_weights['even']:.2%}"
        blue_front_zone = f"{self.blue_zone_weights['front']:.2%}"
        blue_back_zone = f"{self.blue_zone_weights['back']:.2%}"
        blue_odd_pct = f"{self.blue_parity_weights['odd']:.2%}"
        blue_even_pct = f"{self.blue_parity_weights['even']:.2%}"
        
        consecutive_info = ", ".join([f"{count}个连号出现概率{weight:.2%}" for count, weight in self.consecutive_weights.items()])
        sum_min = f"{self.sum_range[0]:.0f}"
        sum_max = f"{self.sum_range[1]:.0f}"
        sum_mean = f"{self.sum_mean:.2f}"
        sum_std = f"{self.sum_std:.2f}"
        
        # 构建报告内容
        report_content = f"""# 双色球预测结果报告

## 1. 预测概述

- 预测时间: {now}
- 数据样本: {sample_count}期历史数据
- 预测方法: 频率分析、模式分析、混合预测、机器学习、相关性分析、集成预测

## 2. 预测方法说明

本预测系统采用了六种不同的预测方法：

### 2.1 基于频率的预测
该方法主要考虑历史数据中各号码的出现频率，结合区间分布和奇偶特征，按权重随机选择号码。

### 2.2 基于模式的预测
该方法重点关注历史数据中的号码模式，如连号情况、和值分布等，生成符合历史模式特征的号码组合。

### 2.3 混合预测
该方法综合考虑频率特征和模式特征，在保证号码组合符合历史模式的同时，优先选择高频号码。

### 2.4 基于机器学习的预测
该方法使用简单的机器学习算法，基于历史数据的时间序列特征进行预测，并添加一定的随机性。

### 2.5 基于相关性的预测
该方法分析号码之间的相关性，优先选择相关性较低的红球组合，以增加多样性，同时考虑红蓝球之间的关联。

### 2.6 集成预测（推荐）
该方法综合以上五种预测方法的结果，选择出现频率最高的组合作为最终预测，具有更高的可靠性。

## 3. 预测结果

### 3.1 基于频率的预测
{freq_predictions_text}

### 3.2 基于模式的预测
{pattern_predictions_text}

### 3.3 混合预测
{hybrid_predictions_text}

### 3.4 基于机器学习的预测
{ml_predictions_text}

### 3.5 基于相关性的预测
{corr_predictions_text}

### 3.6 集成预测（推荐）
{ensemble_predictions_text}

## 4. 预测分析

### 4.1 号码分布分析
{distribution_analysis}

### 4.2 和值分析
{sum_analysis}

### 4.3 连号分析
{consecutive_analysis}

### 4.4 奇偶分析
{parity_analysis}

## 5. 历史数据特征总结

1. 红球号码分布：小区(1-11)占比{red_small_zone}，中区(12-22)占比{red_middle_zone}，大区(23-33)占比{red_large_zone}
2. 红球奇偶比例：奇数占比{red_odd_pct}，偶数占比{red_even_pct}
3. 蓝球号码分布：前区(1-8)占比{blue_front_zone}，后区(9-16)占比{blue_back_zone}
4. 蓝球奇偶比例：奇数占比{blue_odd_pct}，偶数占比{blue_even_pct}
5. 红球连号情况：{consecutive_info}
6. 红球和值范围：{sum_min}-{sum_max}，平均值{sum_mean}，标准差{sum_std}

## 6. 使用建议

1. 推荐优先考虑集成预测方法的结果，该方法综合了多种预测策略，预测结果更加可靠。
2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。
2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。

## 6. 历史数据特征总结

1. 红球号码分布：小区(1-11)占比{self.red_zone_weights['small']:.2%}，中区(12-22)占比{self.red_zone_weights['middle']:.2%}，大区(23-33)占比{self.red_zone_weights['large']:.2%}
2. 红球奇偶比例：奇数占比{self.red_parity_weights['odd']:.2%}，偶数占比{self.red_parity_weights['even']:.2%}
3. 蓝球号码分布：前区(1-8)占比{self.blue_zone_weights['front']:.2%}，后区(9-16)占比{self.blue_zone_weights['back']:.2%}
4. 蓝球奇偶比例：奇数占比{self.blue_parity_weights['odd']:.2%}，偶数占比{self.blue_parity_weights['even']:.2%}
5. 红球连号情况：{', '.join([f"{count}个连号出现概率{weight:.2%}" for count, weight in self.consecutive_weights.items()])}
6. 红球和值范围：{self.sum_range[0]}-{self.sum_range[1]}，平均值{self.sum_mean:.2f}，标准差{self.sum_std:.2f}

"""
        
        # 格式化预测结果
        freq_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于频率的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            freq_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        pattern_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于模式的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            pattern_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        hybrid_predictions_text = ""
        for i, pred in enumerate(all_predictions['混合预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            hybrid_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        ml_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于机器学习的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            ml_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        corr_predictions_text = ""
        for i, pred in enumerate(all_predictions['基于相关性的预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            corr_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball}\n"
        
        ensemble_predictions_text = ""
        for i, pred in enumerate(all_predictions['集成预测']):
            red_balls = [str(ball).zfill(2) for ball in pred['红球']]
            blue_ball = str(pred['蓝球']).zfill(2)
            weight = f"(权重: {pred['权重']:.2f})" if '权重' in pred else ""
            ensemble_predictions_text += f"预测{i+1}: 红球 {' '.join(red_balls)} + 蓝球 {blue_ball} {weight}\n"
        
        # 分析预测结果
        all_red_balls = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                all_red_balls.extend(pred['红球'])
        
        red_counter = Counter(all_red_balls)
        top_red = red_counter.most_common(5)
        bottom_red = red_counter.most_common()[:-6:-1]
        
        distribution_analysis = f"在所有预测结果中，出现频率最高的红球号码为: {', '.join([f'{ball[0]}({ball[1]}次)' for ball in top_red])}\n"
        distribution_analysis += f"出现频率最低的红球号码为: {', '.join([f'{ball[0]}({ball[1]}次)' for ball in bottom_red])}\n"
        
        # 和值分析
        sum_values = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                sum_values.append(sum(pred['红球']))
        
        sum_analysis = f"预测结果的红球和值范围: {min(sum_values)} - {max(sum_values)}\n"
        sum_analysis += f"平均和值: {np.mean(sum_values):.2f}\n"
        sum_analysis += f"和值分布: {Counter([sum_value // 10 * 10 for sum_value in sum_values])}\n"
        
        # 连号分析
        consecutive_counts = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                consecutive_counts.append(self.check_consecutive_numbers(pred['红球']))
        
        consecutive_counter = Counter(consecutive_counts)
        consecutive_analysis = "预测结果中连号情况统计:\n"
        for count, freq in sorted(consecutive_counter.items()):
            consecutive_analysis += f"{count}个连号: {freq}次 ({freq/len(consecutive_counts):.2%})\n"
        
        # 奇偶分析
        odd_counts = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                odd_count = sum(1 for ball in pred['红球'] if ball % 2 == 1)
                odd_counts.append(odd_count)
        
        odd_counter = Counter(odd_counts)
        parity_analysis = "预测结果中奇偶比例统计:\n"
        for count, freq in sorted(odd_counter.items()):
            parity_analysis += f"{count}个奇数 + {6-count}个偶数: {freq}次 ({freq/len(odd_counts):.2%})\n"
        
        # 直接使用f-string拼接报告内容
        report_content = f"""# 双色球预测结果报告

## 1. 预测概述

- 预测时间: {now}
- 数据样本: {sample_count}期历史数据
- 预测方法: 频率分析、模式分析、混合预测、机器学习、相关性分析、集成预测

## 2. 预测方法说明

本预测系统采用了六种不同的预测方法：

### 2.1 基于频率的预测
该方法主要考虑历史数据中各号码的出现频率，结合区间分布和奇偶特征，按权重随机选择号码。

### 2.2 基于模式的预测
该方法重点关注历史数据中的号码模式，如连号情况、和值分布等，生成符合历史模式特征的号码组合。

### 2.3 混合预测
该方法综合考虑频率特征和模式特征，在保证号码组合符合历史模式的同时，优先选择高频号码。

### 2.4 基于机器学习的预测
该方法使用简单的机器学习算法，基于历史数据的时间序列特征进行预测，并添加一定的随机性。

### 2.5 基于相关性的预测
该方法分析号码之间的相关性，优先选择相关性较低的红球组合，以增加多样性，同时考虑红蓝球之间的关联。

### 2.6 集成预测（推荐）
该方法综合以上五种预测方法的结果，选择出现频率最高的组合作为最终预测，具有更高的可靠性。

## 3. 预测结果

### 3.1 基于频率的预测
{freq_predictions_text}

### 3.2 基于模式的预测
{pattern_predictions_text}

### 3.3 混合预测
{hybrid_predictions_text}

### 3.4 基于机器学习的预测
{ml_predictions_text}

### 3.5 基于相关性的预测
{corr_predictions_text}

### 3.6 集成预测（推荐）
{ensemble_predictions_text}

## 4. 预测分析

### 4.1 号码分布分析
{distribution_analysis}

### 4.2 和值分析
{sum_analysis}

### 4.3 连号分析
{consecutive_analysis}

### 4.4 奇偶分析
{parity_analysis}

## 5. 历史数据特征总结

1. 红球号码分布：小区(1-11)占比{red_small_zone}，中区(12-22)占比{red_middle_zone}，大区(23-33)占比{red_large_zone}
2. 红球奇偶比例：奇数占比{red_odd_pct}，偶数占比{red_even_pct}
3. 蓝球号码分布：前区(1-8)占比{blue_front_zone}，后区(9-16)占比{blue_back_zone}
4. 蓝球奇偶比例：奇数占比{blue_odd_pct}，偶数占比{blue_even_pct}
5. 红球连号情况：{consecutive_info}
6. 红球和值范围：{sum_min}-{sum_max}，平均值{sum_mean}，标准差{sum_std}

## 6. 使用建议

1. 推荐优先考虑集成预测方法的结果，该方法综合了多种预测策略，预测结果更加可靠。
2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。"""
        
        # 修复报告中的重复内容
        report_content = report_content.replace("""2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。""", "")
        
        # 修复报告中的错误标题
        report_content = report_content.replace("## 6. 历史数据特征总结", "")
        
        # 保存报告
        report_file = os.path.join(self.output_dir, 'prediction_report.md')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"预测报告已生成: {report_file}")

if __name__ == "__main__":
    # 查找最新的数据文件
    data_dir = "data"
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and 'ssq_history' in f]
    
    if not data_files:
        logger.error("未找到数据文件")
    else:
        # 按修改时间排序，选择最新的文件
        latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(data_dir, x)))[-1]
        data_file = os.path.join(data_dir, latest_file)
        
        logger.info(f"使用数据文件: {data_file}")
        
        # 创建预测器并生成预测
        predictor = ShuangseqiuPredictor(data_file)
        predictions = predictor.generate_predictions(num_predictions=5)
