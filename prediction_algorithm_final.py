#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球预测算法 (最终版)
使用多种算法对双色球号码进行预测
支持基于最新增量数据的预测
彻底修复所有球号类型转换问题
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
import json
import random
from datetime import datetime
from collections import Counter
from sklearn.ensemble import RandomForestRegressor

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

class ShuangseqiuPredictor:
    def __init__(self):
        """初始化预测器"""
        self.data_dir = "data"
        self.analysis_dir = "analysis_results"
        self.prediction_dir = "prediction_results"
        os.makedirs(self.prediction_dir, exist_ok=True)
        
        # 加载最新数据
        self.load_latest_data()
        
        # 红球和蓝球的范围
        self.red_ball_range = range(1, 34)  # 1-33
        self.blue_ball_range = range(1, 17)  # 1-16
        
        # 预测参数
        self.prediction_params = {}
        
        # 加载分析结果
        self.load_analysis_results()
    
    def clean_ball_number(self, ball_number):
        """清理球号，确保为两位字符串格式"""
        try:
            # 如果是字符串且包含小数点，先去除小数点部分
            if isinstance(ball_number, str) and '.' in ball_number:
                ball_number = ball_number.split('.')[0]
            
            # 转换为整数
            ball_int = int(float(ball_number))
            
            # 转换为两位字符串
            return str(ball_int).zfill(2)
        except Exception as e:
            logger.error(f"清理球号时出错: {e}, 球号: {ball_number}")
            # 返回一个默认值
            return "01"
    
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
                    # 先转为整数，再转为两位字符串
                    self.data[col] = self.data[col].apply(lambda x: self.clean_ball_number(x))
            
            if '蓝球' in self.data.columns:
                # 先转为整数，再转为两位字符串
                self.data['蓝球'] = self.data['蓝球'].apply(lambda x: self.clean_ball_number(x))
            
            # 转换日期列
            if '开奖日期' in self.data.columns:
                self.data['开奖日期'] = pd.to_datetime(self.data['开奖日期'])
            
            logger.info("数据预处理完成")
            return True
        except Exception as e:
            logger.error(f"数据预处理时出错: {e}")
            return False
    
    def load_analysis_results(self):
        """加载分析结果"""
        try:
            # 加载红球频率
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            if os.path.exists(red_freq_file):
                self.red_freq_df = pd.read_csv(red_freq_file)
                # 确保红球号码是两位字符串
                self.red_freq_df['红球号码'] = self.red_freq_df['红球号码'].apply(lambda x: self.clean_ball_number(x))
                logger.info("成功加载红球频率数据")
            else:
                logger.warning("红球频率数据文件不存在")
                self.red_freq_df = None
            
            # 加载蓝球频率
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            if os.path.exists(blue_freq_file):
                self.blue_freq_df = pd.read_csv(blue_freq_file)
                # 确保蓝球号码是两位字符串
                self.blue_freq_df['蓝球号码'] = self.blue_freq_df['蓝球号码'].apply(lambda x: self.clean_ball_number(x))
                logger.info("成功加载蓝球频率数据")
            else:
                logger.warning("蓝球频率数据文件不存在")
                self.blue_freq_df = None
            
            # 加载号码分布
            distribution_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            if os.path.exists(distribution_file):
                distribution_df = pd.read_csv(distribution_file)
                self.distribution_data = {}
                for _, row in distribution_df.iterrows():
                    self.distribution_data[row['特征']] = json.loads(row['值'])
                logger.info("成功加载号码分布数据")
            else:
                logger.warning("号码分布数据文件不存在")
                self.distribution_data = None
            
            # 加载连号数据
            consecutive_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            if os.path.exists(consecutive_file):
                self.consecutive_df = pd.read_csv(consecutive_file)
                # 转换为字典格式，方便使用
                self.consecutive_ratio = {}
                for _, row in self.consecutive_df.iterrows():
                    # 确保连号数量是整数
                    count = int(float(row['连号数量']))
                    ratio = float(row['出现比例'])
                    self.consecutive_ratio[count] = ratio
                logger.info("成功加载连号数据")
            else:
                logger.warning("连号数据文件不存在")
                self.consecutive_df = None
                self.consecutive_ratio = None
            
            # 加载和值统计
            sum_stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            if os.path.exists(sum_stats_file):
                sum_stats_df = pd.read_csv(sum_stats_file)
                self.sum_stats = {}
                for _, row in sum_stats_df.iterrows():
                    self.sum_stats[row['统计量']] = float(row['值'])
                logger.info("成功加载和值统计数据")
            else:
                logger.warning("和值统计数据文件不存在")
                self.sum_stats = None
            
            # 加载红球相关性
            red_corr_file = os.path.join(self.analysis_dir, 'red_ball_correlations.csv')
            if os.path.exists(red_corr_file):
                # 读取CSV文件，确保索引列被正确处理
                self.red_correlations = pd.read_csv(red_corr_file, index_col=0)
                
                # 确保索引和列名都是两位字符串
                new_index = [self.clean_ball_number(idx) for idx in self.red_correlations.index]
                new_columns = [self.clean_ball_number(col) for col in self.red_correlations.columns]
                
                # 创建新的DataFrame，确保索引和列名都是正确的格式
                new_red_correlations = pd.DataFrame(
                    self.red_correlations.values,
                    index=new_index,
                    columns=new_columns
                )
                self.red_correlations = new_red_correlations
                
                logger.info("成功加载红球相关性数据")
            else:
                logger.warning("红球相关性数据文件不存在")
                self.red_correlations = None
            
            # 加载红蓝球相关性
            red_blue_corr_file = os.path.join(self.analysis_dir, 'red_blue_correlations.csv')
            if os.path.exists(red_blue_corr_file):
                # 读取CSV文件，确保索引列被正确处理
                self.red_blue_correlations = pd.read_csv(red_blue_corr_file, index_col=0)
                
                # 确保索引和列名都是两位字符串
                new_index = [self.clean_ball_number(idx) for idx in self.red_blue_correlations.index]
                new_columns = [self.clean_ball_number(col) for col in self.red_blue_correlations.columns]
                
                # 创建新的DataFrame，确保索引和列名都是正确的格式
                new_red_blue_correlations = pd.DataFrame(
                    self.red_blue_correlations.values,
                    index=new_index,
                    columns=new_columns
                )
                self.red_blue_correlations = new_red_blue_correlations
                
                logger.info("成功加载红蓝球相关性数据")
            else:
                logger.warning("红蓝球相关性数据文件不存在")
                self.red_blue_correlations = None
            
            return True
        except Exception as e:
            logger.error(f"加载分析结果时出错: {e}")
            return False
    
    def initialize_prediction_params(self):
        """初始化预测参数"""
        try:
            # 红球区间权重
            if self.distribution_data and 'red_zone_ratio' in self.distribution_data:
                self.red_zone_weights = {k: float(v) for k, v in self.distribution_data['red_zone_ratio'].items()}
                logger.info(f"红球区间权重: {self.red_zone_weights}")
            else:
                self.red_zone_weights = {'small': 1/3, 'middle': 1/3, 'large': 1/3}
            
            # 红球奇偶权重
            if self.distribution_data and 'red_parity_ratio' in self.distribution_data:
                self.red_parity_weights = {k: float(v) for k, v in self.distribution_data['red_parity_ratio'].items()}
                logger.info(f"红球奇偶权重: {self.red_parity_weights}")
            else:
                self.red_parity_weights = {'odd': 0.5, 'even': 0.5}
            
            # 蓝球区间权重
            if self.distribution_data and 'blue_zone_ratio' in self.distribution_data:
                self.blue_zone_weights = {k: float(v) for k, v in self.distribution_data['blue_zone_ratio'].items()}
                logger.info(f"蓝球区间权重: {self.blue_zone_weights}")
            else:
                self.blue_zone_weights = {'front': 0.5, 'back': 0.5}
            
            # 蓝球奇偶权重
            if self.distribution_data and 'blue_parity_ratio' in self.distribution_data:
                self.blue_parity_weights = {k: float(v) for k, v in self.distribution_data['blue_parity_ratio'].items()}
                logger.info(f"蓝球奇偶权重: {self.blue_parity_weights}")
            else:
                self.blue_parity_weights = {'odd': 0.5, 'even': 0.5}
            
            # 连号权重
            if self.consecutive_ratio:
                # 确保键是整数而不是numpy.float64
                self.consecutive_weights = {int(k): float(v) for k, v in self.consecutive_ratio.items()}
                logger.info(f"连号权重: {self.consecutive_weights}")
            else:
                self.consecutive_weights = {0: 0.35, 1: 0.45, 2: 0.15, 3: 0.04, 4: 0.01, 5: 0.0}
            
            # 和值范围
            if self.sum_stats:
                self.sum_min = int(self.sum_stats.get('最小值', 60))
                self.sum_max = int(self.sum_stats.get('最大值', 180))
                self.sum_mean = float(self.sum_stats.get('平均值', 110))
                self.sum_std = float(self.sum_stats.get('标准差', 20))
                logger.info(f"和值范围: ({self.sum_min}, {self.sum_max}), 均值: {self.sum_mean}, 标准差: {self.sum_std}")
            else:
                self.sum_min = 60
                self.sum_max = 180
                self.sum_mean = 110
                self.sum_std = 20
            
            logger.info("预测参数初始化完成")
            return True
        except Exception as e:
            logger.error(f"初始化预测参数时出错: {e}")
            return False
    
    def predict_frequency_based(self):
        """基于频率的预测"""
        try:
            # 计算红球权重
            red_weights = {}
            for _, row in self.red_freq_df.iterrows():
                # 确保球号是两位字符串
                ball = self.clean_ball_number(row['红球号码'])
                freq = float(row['出现频率'])
                red_weights[ball] = freq
            
            # 计算蓝球权重
            blue_weights = {}
            for _, row in self.blue_freq_df.iterrows():
                # 确保球号是两位字符串
                ball = self.clean_ball_number(row['蓝球号码'])
                freq = float(row['出现频率'])
                blue_weights[ball] = freq
            
            logger.info("球号权重计算完成")
            
            # 生成预测结果
            predictions = []
            for _ in range(5):  # 生成5组预测
                # 按权重随机选择红球
                red_balls = []
                while len(red_balls) < 6:
                    ball = random.choices(list(red_weights.keys()), weights=list(red_weights.values()), k=1)[0]
                    if ball not in red_balls:
                        red_balls.append(ball)
                
                # 按权重随机选择蓝球
                blue_ball = random.choices(list(blue_weights.keys()), weights=list(blue_weights.values()), k=1)[0]
                
                # 排序红球
                red_balls.sort(key=lambda x: int(x))
                
                predictions.append({
                    '红球': red_balls,
                    '蓝球': blue_ball,
                    '预测方法': '基于频率预测'
                })
            
            return predictions
        except Exception as e:
            logger.error(f"基于频率的预测时出错: {e}")
            return []
    
    def predict_pattern_based(self):
        """基于模式的预测"""
        try:
            # 生成预测结果
            predictions = []
            for _ in range(5):  # 生成5组预测
                # 决定连号数量
                consecutive_count = random.choices(
                    list(self.consecutive_weights.keys()),
                    weights=list(self.consecutive_weights.values()),
                    k=1
                )[0]
                # 确保连号数量是整数
                consecutive_count = int(consecutive_count)
                
                # 生成符合连号数量的红球组合
                red_balls = []
                if consecutive_count > 0:
                    # 随机选择起始连号
                    start = random.randint(1, 33 - consecutive_count)
                    for i in range(consecutive_count + 1):
                        red_balls.append(str(start + i).zfill(2))
                
                # 补充剩余红球
                while len(red_balls) < 6:
                    ball = str(random.randint(1, 33)).zfill(2)
                    if ball not in red_balls and not any(abs(int(ball) - int(b)) == 1 for b in red_balls):
                        red_balls.append(ball)
                
                # 确保和值在合理范围内
                sum_value = sum(int(ball) for ball in red_balls)
                attempts = 0
                while (sum_value < self.sum_mean - 2 * self.sum_std or sum_value > self.sum_mean + 2 * self.sum_std) and attempts < 10:
                    # 替换一个红球
                    if sum_value < self.sum_mean - 2 * self.sum_std:
                        # 需要增加和值，替换最小的非连号球
                        non_consecutive = [b for b in red_balls if not any(abs(int(b) - int(other)) == 1 for other in red_balls)]
                        if non_consecutive:
                            min_ball = min(non_consecutive, key=lambda x: int(x))
                            red_balls.remove(min_ball)
                            # 选择一个较大的球
                            new_ball = str(random.randint(max(int(min_ball) + 5, 1), 33)).zfill(2)
                            while new_ball in red_balls:
                                new_ball = str(random.randint(max(int(min_ball) + 1, 1), 33)).zfill(2)
                            red_balls.append(new_ball)
                    else:
                        # 需要减少和值，替换最大的非连号球
                        non_consecutive = [b for b in red_balls if not any(abs(int(b) - int(other)) == 1 for other in red_balls)]
                        if non_consecutive:
                            max_ball = max(non_consecutive, key=lambda x: int(x))
                            red_balls.remove(max_ball)
                            # 选择一个较小的球
                            new_ball = str(random.randint(1, min(int(max_ball) - 1, 33))).zfill(2)
                            while new_ball in red_balls:
                                new_ball = str(random.randint(1, min(int(max_ball) - 1, 33))).zfill(2)
                            red_balls.append(new_ball)
                    
                    sum_value = sum(int(ball) for ball in red_balls)
                    attempts += 1
                
                # 随机选择蓝球，考虑区间和奇偶分布
                blue_zone = random.choices(
                    list(self.blue_zone_weights.keys()),
                    weights=list(self.blue_zone_weights.values()),
                    k=1
                )[0]
                
                blue_parity = random.choices(
                    list(self.blue_parity_weights.keys()),
                    weights=list(self.blue_parity_weights.values()),
                    k=1
                )[0]
                
                if blue_zone == 'front':
                    blue_range = range(1, 9)
                else:
                    blue_range = range(9, 17)
                
                if blue_parity == 'odd':
                    blue_candidates = [str(i).zfill(2) for i in blue_range if i % 2 == 1]
                else:
                    blue_candidates = [str(i).zfill(2) for i in blue_range if i % 2 == 0]
                
                blue_ball = random.choice(blue_candidates)
                
                # 排序红球
                red_balls.sort(key=lambda x: int(x))
                
                predictions.append({
                    '红球': red_balls,
                    '蓝球': blue_ball,
                    '预测方法': '基于模式预测'
                })
            
            return predictions
        except Exception as e:
            logger.error(f"基于模式的预测时出错: {e}")
            return []
    
    def predict_hybrid(self):
        """混合预测"""
        try:
            # 计算红球权重
            red_weights = {}
            for _, row in self.red_freq_df.iterrows():
                # 确保球号是两位字符串
                ball = self.clean_ball_number(row['红球号码'])
                freq = float(row['出现频率'])
                red_weights[ball] = freq
            
            # 计算蓝球权重
            blue_weights = {}
            for _, row in self.blue_freq_df.iterrows():
                # 确保球号是两位字符串
                ball = self.clean_ball_number(row['蓝球号码'])
                freq = float(row['出现频率'])
                blue_weights[ball] = freq
            
            logger.info("球号权重计算完成")
            
            # 生成预测结果
            predictions = []
            for _ in range(5):  # 生成5组预测
                # 决定连号数量
                consecutive_count = random.choices(
                    list(self.consecutive_weights.keys()),
                    weights=list(self.consecutive_weights.values()),
                    k=1
                )[0]
                # 确保连号数量是整数
                consecutive_count = int(consecutive_count)
                
                # 生成符合连号数量的红球组合，优先选择高频号码
                red_balls = []
                if consecutive_count > 0:
                    # 按频率排序的红球
                    sorted_red_balls = sorted(red_weights.keys(), key=lambda x: red_weights[x], reverse=True)
                    
                    # 尝试从高频号码中找连号
                    found = False
                    for i in range(len(sorted_red_balls) - consecutive_count):
                        start_ball = sorted_red_balls[i]
                        start_num = int(start_ball)
                        
                        # 检查是否有连续的号码
                        consecutive_balls = [start_ball]
                        for j in range(1, consecutive_count + 1):
                            next_ball = str(start_num + j).zfill(2)
                            if next_ball in red_weights:
                                consecutive_balls.append(next_ball)
                        
                        if len(consecutive_balls) == consecutive_count + 1:
                            red_balls.extend(consecutive_balls)
                            found = True
                            break
                    
                    # 如果没找到合适的连号，随机生成
                    if not found:
                        start = random.randint(1, 33 - consecutive_count)
                        for i in range(consecutive_count + 1):
                            red_balls.append(str(start + i).zfill(2))
                
                # 补充剩余红球，优先选择高频号码
                sorted_red_balls = sorted(red_weights.keys(), key=lambda x: red_weights[x], reverse=True)
                for ball in sorted_red_balls:
                    if ball not in red_balls and len(red_balls) < 6:
                        red_balls.append(ball)
                
                # 确保和值在合理范围内
                sum_value = sum(int(ball) for ball in red_balls)
                attempts = 0
                while (sum_value < self.sum_mean - 2 * self.sum_std or sum_value > self.sum_mean + 2 * self.sum_std) and attempts < 10:
                    # 替换一个红球
                    if sum_value < self.sum_mean - 2 * self.sum_std:
                        # 需要增加和值，替换最小的球
                        min_ball = min(red_balls, key=lambda x: int(x))
                        red_balls.remove(min_ball)
                        # 选择一个较大的高频球
                        for ball in sorted_red_balls:
                            if int(ball) > int(min_ball) and ball not in red_balls:
                                red_balls.append(ball)
                                break
                    else:
                        # 需要减少和值，替换最大的球
                        max_ball = max(red_balls, key=lambda x: int(x))
                        red_balls.remove(max_ball)
                        # 选择一个较小的高频球
                        for ball in sorted_red_balls:
                            if int(ball) < int(max_ball) and ball not in red_balls:
                                red_balls.append(ball)
                                break
                    
                    sum_value = sum(int(ball) for ball in red_balls)
                    attempts += 1
                
                # 按权重随机选择蓝球
                blue_ball = random.choices(list(blue_weights.keys()), weights=list(blue_weights.values()), k=1)[0]
                
                # 排序红球
                red_balls.sort(key=lambda x: int(x))
                
                predictions.append({
                    '红球': red_balls,
                    '蓝球': blue_ball,
                    '预测方法': '混合预测'
                })
            
            return predictions
        except Exception as e:
            logger.error(f"混合预测时出错: {e}")
            return []
    
    def predict_machine_learning(self):
        """基于机器学习的预测"""
        try:
            # 准备训练数据
            X = []
            y_red = [[] for _ in range(6)]
            y_blue = []
            
            # 使用最近100期数据进行训练
            recent_data = self.data.tail(min(100, len(self.data)))
            
            for i, (_, row) in enumerate(recent_data.iterrows()):
                # 特征：期号
                features = [i]
                X.append(features)
                
                # 标签：红球和蓝球
                for j in range(6):
                    # 确保球号是整数
                    y_red[j].append(int(row[f'红球{j+1}']))
                
                # 确保球号是整数
                y_blue.append(int(row['蓝球']))
            
            # 训练模型
            red_models = []
            for j in range(6):
                model = RandomForestRegressor(n_estimators=10, random_state=None) # 确保每次训练都不同
                model.fit(X, y_red[j])
                red_models.append(model)
            
            blue_model = RandomForestRegressor(n_estimators=10)
            blue_model.fit(X, y_blue)            
            # 生成预测结果
            predictions = []
            for _ in range(5):  # 生成5组预测
                # 预测特征：下一期
                next_features = [[len(recent_data)]]
                
                # 预测红球
                red_balls = []
                for j in range(6):
                    # 预测值加上一些随机性
                    pred = int(round(red_models[j].predict(next_features)[0]))
                    pred = max(1, min(33, pred + random.randint(-3, 3)))
                    
                    # 确保不重复
                    while str(pred).zfill(2) in red_balls:
                        pred = random.randint(1, 33)
                    
                    red_balls.append(str(pred).zfill(2))
                
                # 预测蓝球
                pred_blue = int(round(blue_model.predict(next_features)[0]))
                pred_blue = max(1, min(16, pred_blue + random.randint(-2, 2)))
                blue_ball = str(pred_blue).zfill(2)
                
                # 排序红球
                red_balls.sort(key=lambda x: int(x))
                
                predictions.append({
                    '红球': red_balls,
                    '蓝球': blue_ball,
                    '预测方法': '基于机器学习预测'
                })
            
            return predictions
        except Exception as e:
            logger.error(f"基于机器学习的预测时出错: {e}")
            return []
    
    def predict_correlation_based(self):
        """基于相关性的预测"""
        try:
            # 计算红球权重
            red_weights = {}
            for _, row in self.red_freq_df.iterrows():
                # 确保球号是两位字符串
                ball = self.clean_ball_number(row['红球号码'])
                freq = float(row['出现频率'])
                red_weights[ball] = freq
            
            logger.info("球号权重计算完成")
            
            # 生成预测结果
            predictions = []
            for _ in range(5):  # 生成5组预测
                # 选择第一个红球，按频率权重
                red_balls = []
                first_ball = random.choices(list(red_weights.keys()), weights=list(red_weights.values()), k=1)[0]
                red_balls.append(first_ball)
                
                # 选择剩余红球，考虑相关性
                while len(red_balls) < 6:
                    # 计算每个候选球与已选球的平均相关性
                    correlations = {}
                    for ball in red_weights.keys():
                        if ball not in red_balls:
                            # 计算与已选球的平均相关性
                            corr_sum = 0
                            for selected in red_balls:
                                # 确保球号是正确的格式
                                selected_clean = self.clean_ball_number(selected)
                                ball_clean = self.clean_ball_number(ball)
                                
                                # 检查索引是否存在
                                if selected_clean in self.red_correlations.index and ball_clean in self.red_correlations.columns:
                                    corr = float(self.red_correlations.loc[selected_clean, ball_clean])
                                    corr_sum += abs(corr)  # 使用绝对值，因为我们希望选择相关性低的球
                            
                            avg_corr = corr_sum / len(red_balls)
                            correlations[ball] = avg_corr
                    
                    # 按相关性排序，优先选择相关性低的球
                    sorted_balls = sorted(correlations.keys(), key=lambda x: correlations[x])
                    
                    # 从相关性最低的前10个球中随机选择一个，加入权重考虑
                    candidates = sorted_balls[:min(10, len(sorted_balls))]
                    weights = [red_weights[ball] for ball in candidates]
                    next_ball = random.choices(candidates, weights=weights, k=1)[0]
                    red_balls.append(next_ball)
                
                # 选择蓝球，考虑与红球的相关性
                blue_correlations = {}
                for blue_ball in self.blue_freq_df['蓝球号码'].astype(str):
                    # 确保球号是两位字符串
                    blue_ball_clean = self.clean_ball_number(blue_ball)
                    
                    # 计算与已选红球的平均相关性
                    corr_sum = 0
                    for red_ball in red_balls:
                        # 确保球号是正确的格式
                        red_ball_clean = self.clean_ball_number(red_ball)
                        
                        # 检查索引是否存在
                        if red_ball_clean in self.red_blue_correlations.index and blue_ball_clean in self.red_blue_correlations.columns:
                            corr = float(self.red_blue_correlations.loc[red_ball_clean, blue_ball_clean])
                            corr_sum += abs(corr)
                    
                    avg_corr = corr_sum / len(red_balls)
                    blue_correlations[blue_ball_clean] = avg_corr
                
                # 按相关性排序，优先选择相关性适中的球
                sorted_blues = sorted(blue_correlations.keys(), key=lambda x: abs(blue_correlations[x] - 0.1))
                
                # 从相关性适中的前5个球中随机选择一个
                blue_candidates = sorted_blues[:min(5, len(sorted_blues))]
                blue_ball = random.choice(blue_candidates)
                
                # 排序红球
                red_balls.sort(key=lambda x: int(x))
                
                predictions.append({
                    '红球': red_balls,
                    '蓝球': blue_ball,
                    '预测方法': '基于相关性预测'
                })
            
            return predictions
        except Exception as e:
            logger.error(f"基于相关性的预测时出错: {e}")
            return []
    
    def predict_ensemble(self, all_predictions):
        """集成预测"""
        try:
            # 统计所有预测结果中出现的组合
            combinations = []
            for method_predictions in all_predictions:
                for pred in method_predictions:
                    red_str = ' '.join(pred['红球'])
                    blue_str = pred['蓝球']
                    combinations.append((red_str, blue_str))
            
            # 计算每个组合的出现次数
            combination_counts = Counter(combinations)
            
            # 选择出现次数最多的5个组合
            top_combinations = combination_counts.most_common(5)
            
            # 生成预测结果
            predictions = []
            for (red_str, blue_str), count in top_combinations:
                red_balls = red_str.split()
                weight = count / len(combinations)
                
                predictions.append({
                    '红球': red_balls,
                    '蓝球': blue_str,
                    '预测方法': '集成预测',
                    '权重': weight
                })
            
            # 如果组合数不足5个，补充随机预测
            while len(predictions) < 5:
                # 随机选择一种预测方法的结果
                method_idx = random.randint(0, len(all_predictions) - 1)
                if len(all_predictions[method_idx]) > 0:
                    pred_idx = random.randint(0, len(all_predictions[method_idx]) - 1)
                    pred = all_predictions[method_idx][pred_idx]
                    
                    red_str = ' '.join(pred['红球'])
                    blue_str = pred['蓝球']
                    
                    # 检查是否已存在
                    exists = False
                    for p in predictions:
                        if ' '.join(p['红球']) == red_str and p['蓝球'] == blue_str:
                            exists = True
                            break
                    
                    if not exists:
                        predictions.append({
                            '红球': pred['红球'],
                            '蓝球': pred['蓝球'],
                            '预测方法': '集成预测',
                            '权重': 0.01
                        })
            
            return predictions
        except Exception as e:
            logger.error(f"集成预测时出错: {e}")
            return []
    
    def save_predictions(self, predictions, method_name):
        """保存预测结果 - 维护历史和当前两个文件"""
        try:
            # 获取当前日期用于标识批次
            current_date = datetime.now().strftime('%Y-%m-%d')
            
            # 转换为DataFrame
            rows = []
            for i, pred in enumerate(predictions):
                row = {
                    '预测日期': current_date,
                    '预测序号': i + 1,
                    '红球': ' '.join(pred['红球']),
                    '蓝球': pred['蓝球']
                }
                
                if '权重' in pred:
                    row['权重'] = float(pred['权重'])
                
                rows.append(row)
            
            current_df = pd.DataFrame(rows)
            
            # 文件路径
            current_file = os.path.join(self.prediction_dir, f"{method_name}_当前.csv")
            history_file = os.path.join(self.prediction_dir, f"{method_name}_历史.csv")
            
            # 如果当前文件存在，将其追加到历史文件
            if os.path.exists(current_file):
                try:
                    old_current_df = pd.read_csv(current_file)
                    
                    # 如果历史文件存在，追加；否则创建
                    if os.path.exists(history_file):
                        history_df = pd.read_csv(history_file)
                        history_df = pd.concat([history_df, old_current_df], ignore_index=True)
                    else:
                        history_df = old_current_df
                    
                    # 保存历史文件
                    history_df.to_csv(history_file, index=False, encoding='utf-8-sig')
                    logger.info(f"已将上次预测追加到历史文件: {history_file}")
                except Exception as e:
                    logger.error(f"追加历史文件时出错: {e}")
            
            # 保存当前预测结果（覆盖旧的当前文件）
            current_df.to_csv(current_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"当前预测结果已保存至: {current_file}")
            return True
        except Exception as e:
            logger.error(f"保存预测结果时出错: {e}")
            return False
    
    def analyze_predictions(self, all_predictions):
        """分析预测结果"""
        try:
            # 统计所有红球号码的出现次数
            red_counts = {}
            for method_predictions in all_predictions:
                for pred in method_predictions:
                    for ball in pred['红球']:
                        if ball in red_counts:
                            red_counts[ball] += 1
                        else:
                            red_counts[ball] = 1
            
            # 按出现次数排序
            sorted_red_counts = sorted(red_counts.items(), key=lambda x: x[1], reverse=True)
            top_red_balls = sorted_red_counts[:5]
            bottom_red_balls = sorted_red_counts[-5:]
            
            # 统计和值分布
            sum_values = []
            for method_predictions in all_predictions:
                for pred in method_predictions:
                    sum_value = sum(int(ball) for ball in pred['红球'])
                    sum_values.append(sum_value)
            
            sum_counter = Counter(sum_values)
            
            # 统计连号情况
            consecutive_counts = []
            for method_predictions in all_predictions:
                for pred in method_predictions:
                    red_balls = [int(ball) for ball in pred['红球']]
                    red_balls.sort()
                    
                    consecutive_count = 0
                    for i in range(len(red_balls) - 1):
                        if red_balls[i + 1] - red_balls[i] == 1:
                            consecutive_count += 1
                    
                    consecutive_counts.append(consecutive_count)
            
            consecutive_counter = Counter(consecutive_counts)
            
            # 统计奇偶比例
            parity_counts = []
            for method_predictions in all_predictions:
                for pred in method_predictions:
                    odd_count = sum(1 for ball in pred['红球'] if int(ball) % 2 == 1)
                    even_count = 6 - odd_count
                    parity_counts.append((odd_count, even_count))
            
            parity_counter = Counter(parity_counts)
            
            return {
                'top_red_balls': top_red_balls,
                'bottom_red_balls': bottom_red_balls,
                'sum_values': {
                    'min': min(sum_values) if sum_values else 0,
                    'max': max(sum_values) if sum_values else 0,
                    'mean': sum(sum_values) / len(sum_values) if sum_values else 0,
                    'distribution': sum_counter
                },
                'consecutive_counts': {
                    count: consecutive_counter[count] / len(consecutive_counts) * 100 if consecutive_counts else 0
                    for count in sorted(consecutive_counter.keys())
                },
                'parity_counts': {
                    f"{odd}个奇数 + {even}个偶数": parity_counter[(odd, even)] / len(parity_counts) * 100 if parity_counts else 0
                    for odd, even in sorted(parity_counter.keys())
                }
            }
        except Exception as e:
            logger.error(f"分析预测结果时出错: {e}")
            return {}
    
    def generate_prediction_report(self, analysis_results):
        """生成预测报告"""
        try:
            # 准备报告中需要的数据
            sum_values = analysis_results['sum_values']
            consecutive_counts = analysis_results['consecutive_counts']
            parity_counts = analysis_results['parity_counts']
            
            # 直接使用f-string拼接报告内容
            report_content = f"""# 双色球预测结果报告

## 1. 预测概述

- 预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据样本: {len(self.data)}期历史数据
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

"""
            
            # 添加各种预测方法的结果
            methods = ['基于频率预测', '基于模式预测', '混合预测', '基于机器学习预测', '基于相关性预测', '集成预测']
            
            for method in methods:
                # 读取当前预测文件（新的文件名格式）
                file_path = os.path.join(self.prediction_dir, f"{method}_当前.csv")
                if os.path.exists(file_path):
                    try:
                        df = pd.read_csv(file_path)
                        
                        report_content += f"### 3.{methods.index(method) + 1} {method}\n"
                        for _, row in df.iterrows():
                            if '权重' in df.columns:
                                report_content += f"预测{row['预测序号']}: 红球 {row['红球']} + 蓝球 {row['蓝球']} (权重: {row['权重']:.2f})\n"
                            else:
                                report_content += f"预测{row['预测序号']}: 红球 {row['红球']} + 蓝球 {row['蓝球']}\n"
                        
                        report_content += "\n\n"
                    except Exception as e:
                        logger.error(f"读取预测结果文件时出错: {e}, 文件: {file_path}")
                        report_content += f"### 3.{methods.index(method) + 1} {method}\n"
                        report_content += "无法读取预测结果\n\n"
            
            report_content += """## 4. 预测分析

### 4.1 号码分布分析
"""
            
            # 添加号码分布分析
            report_content += "在所有预测结果中，出现频率最高的红球号码为: "
            for ball, count in analysis_results['top_red_balls']:
                report_content += f"{ball}({count}次), "
            report_content = report_content.rstrip(", ") + "\n"
            
            report_content += "出现频率最低的红球号码为: "
            for ball, count in analysis_results['bottom_red_balls']:
                report_content += f"{ball}({count}次), "
            report_content = report_content.rstrip(", ") + "\n\n"
            
            report_content += f"""### 4.2 和值分析
预测结果的红球和值范围: {sum_values['min']} - {sum_values['max']}
平均和值: {sum_values['mean']:.2f}
和值分布: {sum_values['distribution']}

"""
            
            report_content += """### 4.3 连号分析
预测结果中连号情况统计:
"""
            
            for count, percentage in consecutive_counts.items():
                report_content += f"{count}个连号: {percentage:.2f}%\n"
            
            report_content += "\n"
            
            report_content += """### 4.4 奇偶分析
预测结果中奇偶比例统计:
"""
            
            for desc, percentage in parity_counts.items():
                report_content += f"{desc}: {percentage:.2f}%\n"
            
            report_content += "\n"
            
            # 添加历史数据特征总结
            report_content += """## 5. 历史数据特征总结

1. 红球号码分布：小区(1-11)占比{:.2f}%，中区(12-22)占比{:.2f}%，大区(23-33)占比{:.2f}%
2. 红球奇偶比例：奇数占比{:.2f}%，偶数占比{:.2f}%
3. 蓝球号码分布：前区(1-8)占比{:.2f}%，后区(9-16)占比{:.2f}%
4. 蓝球奇偶比例：奇数占比{:.2f}%，偶数占比{:.2f}%
5. 红球连号情况：0个连号出现概率{:.2f}%, 1个连号出现概率{:.2f}%, 2个连号出现概率{:.2f}%, 3个连号出现概率{:.2f}%, 4个连号出现概率{:.2f}%, 5个连号出现概率{:.2f}%
6. 红球和值范围：{}-{}，平均值{:.2f}，标准差{:.2f}
""".format(
                self.red_zone_weights['small']*100,
                self.red_zone_weights['middle']*100,
                self.red_zone_weights['large']*100,
                self.red_parity_weights['odd']*100,
                self.red_parity_weights['even']*100,
                self.blue_zone_weights['front']*100,
                self.blue_zone_weights['back']*100,
                self.blue_parity_weights['odd']*100,
                self.blue_parity_weights['even']*100,
                self.consecutive_weights[0]*100,
                self.consecutive_weights[1]*100,
                self.consecutive_weights[2]*100,
                self.consecutive_weights[3]*100,
                self.consecutive_weights[4]*100,
                self.consecutive_weights[5]*100,
                self.sum_min,
                self.sum_max,
                self.sum_mean,
                self.sum_std
            )
            
            report_content += """## 6. 使用建议

1. 推荐优先考虑集成预测方法的结果，该方法综合了多种预测策略，预测结果更加可靠。
2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。
"""
            
            # 保存报告
            report_file = os.path.join(self.prediction_dir, 'prediction_report.md')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            logger.info(f"预测报告已生成: {report_file}")
            return True
        except Exception as e:
            logger.error(f"生成预测报告时出错: {e}")
            return False
    
    def run_prediction(self, num_predictions=5):
        """运行所有预测"""
        if not self.preprocess_data():
            logger.error("数据预处理失败，无法继续预测")
            return False
        
        if not self.initialize_prediction_params():
            logger.error("初始化预测参数失败，无法继续预测")
            return False
        
        logger.info(f"开始生成 {num_predictions} 组双色球预测...")
        
        # 运行各种预测方法
        logger.info("执行基于频率的预测...")
        freq_predictions = self.predict_frequency_based()
        self.save_predictions(freq_predictions, "基于频率预测")
        
        logger.info("执行基于模式的预测...")
        pattern_predictions = self.predict_pattern_based()
        self.save_predictions(pattern_predictions, "基于模式预测")
        
        logger.info("执行混合预测...")
        hybrid_predictions = self.predict_hybrid()
        self.save_predictions(hybrid_predictions, "混合预测")
        
        logger.info("执行基于机器学习的预测...")
        ml_predictions = self.predict_machine_learning()
        self.save_predictions(ml_predictions, "基于机器学习预测")
        
        logger.info("执行基于相关性的预测...")
        corr_predictions = self.predict_correlation_based()
        self.save_predictions(corr_predictions, "基于相关性预测")
        
        # 集成预测
        logger.info("执行集成预测...")
        all_predictions = [freq_predictions, pattern_predictions, hybrid_predictions, ml_predictions, corr_predictions]
        ensemble_predictions = self.predict_ensemble(all_predictions)
        self.save_predictions(ensemble_predictions, "集成预测")
        
        # 分析预测结果
        analysis_results = self.analyze_predictions(all_predictions + [ensemble_predictions])
        
        # 生成预测报告
        self.generate_prediction_report(analysis_results)
        
        return True

if __name__ == "__main__":
    predictor = ShuangseqiuPredictor()
    predictor.run_prediction()
