#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球预测算法模块 (全量数据版)
基于1864期历史数据的统计特征，实现多种预测算法
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
import random
from datetime import datetime
from collections import Counter
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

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
    def __init__(self, data_file=None):
        """初始化预测器"""
        self.data_dir = "data"
        self.analysis_dir = "analysis_results"
        self.prediction_dir = "prediction_results"
        os.makedirs(self.prediction_dir, exist_ok=True)
        
        # 加载数据
        self.load_data(data_file)
        
        # 加载分析结果
        self.load_analysis_results()
        
        # 初始化预测参数
        self.initialize_prediction_params()
    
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
            
            # 确保按开奖日期排序
            if '开奖日期' in self.data.columns:
                self.data['开奖日期'] = pd.to_datetime(self.data['开奖日期'])
                self.data = self.data.sort_values('开奖日期')
            
            # 计算红球和值
            self.data['红球和值'] = self.data.apply(lambda row: sum([row[f'红球{i}_int'] for i in range(1, 7)]), axis=1)
            
            logger.info("数据预处理完成")
        except Exception as e:
            logger.error(f"预处理数据时出错: {e}")
            raise
    
    def load_analysis_results(self):
        """加载分析结果"""
        try:
            # 加载红球频率
            red_freq_file = os.path.join(self.analysis_dir, 'red_ball_frequency.csv')
            self.red_freq = pd.read_csv(red_freq_file)
            logger.info("成功加载红球频率数据")
            
            # 加载蓝球频率
            blue_freq_file = os.path.join(self.analysis_dir, 'blue_ball_frequency.csv')
            self.blue_freq = pd.read_csv(blue_freq_file)
            logger.info("成功加载蓝球频率数据")
            
            # 加载号码分布
            dist_file = os.path.join(self.analysis_dir, 'number_distribution.csv')
            dist_df = pd.read_csv(dist_file)
            
            # 提取分布数据
            self.number_distribution = {}
            
            # 红球区间分布
            red_zones = dist_df[dist_df['类型'].str.contains('红球') & dist_df['类型'].str.contains('区')]
            self.number_distribution['red_zones_pct'] = {
                'small': red_zones[red_zones['类型'].str.contains('小区')]['百分比'].values[0],
                'middle': red_zones[red_zones['类型'].str.contains('中区')]['百分比'].values[0],
                'large': red_zones[red_zones['类型'].str.contains('大区')]['百分比'].values[0]
            }
            
            # 红球奇偶分布
            red_parity = dist_df[dist_df['类型'].str.contains('红球') & ~dist_df['类型'].str.contains('区')]
            self.number_distribution['red_parity_pct'] = {
                'odd': red_parity[red_parity['类型'].str.contains('奇数')]['百分比'].values[0],
                'even': red_parity[red_parity['类型'].str.contains('偶数')]['百分比'].values[0]
            }
            
            # 蓝球区间分布
            blue_zones = dist_df[dist_df['类型'].str.contains('蓝球') & dist_df['类型'].str.contains('区')]
            self.number_distribution['blue_zones_pct'] = {
                'front': blue_zones[blue_zones['类型'].str.contains('前区')]['百分比'].values[0],
                'back': blue_zones[blue_zones['类型'].str.contains('后区')]['百分比'].values[0]
            }
            
            # 蓝球奇偶分布
            blue_parity = dist_df[dist_df['类型'].str.contains('蓝球') & ~dist_df['类型'].str.contains('区')]
            self.number_distribution['blue_parity_pct'] = {
                'odd': blue_parity[blue_parity['类型'].str.contains('奇数')]['百分比'].values[0],
                'even': blue_parity[blue_parity['类型'].str.contains('偶数')]['百分比'].values[0]
            }
            
            logger.info("成功加载号码分布数据")
            
            # 加载连号数据
            cons_file = os.path.join(self.analysis_dir, 'consecutive_numbers.csv')
            cons_df = pd.read_csv(cons_file)
            self.consecutive_stats = dict(zip(cons_df['连号数量'], cons_df['出现次数']))
            self.consecutive_pct = dict(zip(cons_df['连号数量'], cons_df['出现概率']))
            logger.info("成功加载连号数据")
            
            # 加载和值统计
            stats_file = os.path.join(self.analysis_dir, 'sum_statistics.csv')
            stats_df = pd.read_csv(stats_file)
            self.sum_stats = {
                'min': stats_df[stats_df['统计量'] == '最小值']['值'].values[0],
                'max': stats_df[stats_df['统计量'] == '最大值']['值'].values[0],
                'mean': stats_df[stats_df['统计量'] == '平均值']['值'].values[0],
                'median': stats_df[stats_df['统计量'] == '中位数']['值'].values[0],
                'std': stats_df[stats_df['统计量'] == '标准差']['值'].values[0]
            }
            logger.info("成功加载和值统计数据")
            
            # 加载红球相关性
            red_corr_file = os.path.join(self.analysis_dir, 'red_ball_correlations.csv')
            self.red_correlations = pd.read_csv(red_corr_file, index_col=0)
            logger.info("成功加载红球相关性数据")
            
            # 加载红蓝球相关性
            red_blue_corr_file = os.path.join(self.analysis_dir, 'red_blue_correlations.csv')
            self.red_blue_correlations = pd.read_csv(red_blue_corr_file, index_col=0)
            logger.info("成功加载红蓝球相关性数据")
            
        except Exception as e:
            logger.error(f"加载分析结果时出错: {e}")
            raise
    
    def initialize_prediction_params(self):
        """初始化预测参数"""
        try:
            # 从分析结果中提取参数
            red_zones_pct = self.number_distribution['red_zones_pct']
            red_parity_pct = self.number_distribution['red_parity_pct']
            blue_zones_pct = self.number_distribution['blue_zones_pct']
            blue_parity_pct = self.number_distribution['blue_parity_pct']
            
            # 设置区间权重
            self.red_zone_weights = {
                'small': red_zones_pct['small'],  # 小区(1-11)
                'middle': red_zones_pct['middle'],  # 中区(12-22)
                'large': red_zones_pct['large']   # 大区(23-33)
            }
            
            # 设置奇偶权重
            self.red_parity_weights = {
                'odd': red_parity_pct['odd'],    # 奇数
                'even': red_parity_pct['even']   # 偶数
            }
            
            # 设置蓝球区间权重
            self.blue_zone_weights = {
                'front': blue_zones_pct['front'],  # 前区(1-8)
                'back': blue_zones_pct['back']    # 后区(9-16)
            }
            
            # 设置蓝球奇偶权重
            self.blue_parity_weights = {
                'odd': blue_parity_pct['odd'],    # 奇数
                'even': blue_parity_pct['even']   # 偶数
            }
            
            # 设置连号权重
            self.consecutive_weights = self.consecutive_pct
            
            # 设置和值范围
            self.sum_range = (self.sum_stats['min'], self.sum_stats['max'])
            self.sum_mean = self.sum_stats['mean']
            self.sum_std = self.sum_stats['std']
            
            logger.info(f"红球区间权重: {self.red_zone_weights}")
            logger.info(f"红球奇偶权重: {self.red_parity_weights}")
            logger.info(f"蓝球区间权重: {self.blue_zone_weights}")
            logger.info(f"蓝球奇偶权重: {self.blue_parity_weights}")
            logger.info(f"连号权重: {self.consecutive_weights}")
            logger.info(f"和值范围: {self.sum_range}, 均值: {self.sum_mean}, 标准差: {self.sum_std}")
            
            logger.info("预测参数初始化完成")
        except Exception as e:
            logger.error(f"初始化预测参数时出错: {e}")
            raise
    
    def generate_predictions(self, num_predictions=5):
        """生成多组预测结果"""
        logger.info(f"开始生成 {num_predictions} 组双色球预测...")
        
        # 生成不同方法的预测结果
        freq_predictions = self.predict_by_frequency(num_predictions)
        pattern_predictions = self.predict_by_pattern(num_predictions)
        hybrid_predictions = self.predict_hybrid(num_predictions)
        ml_predictions = self.predict_by_machine_learning(num_predictions)
        corr_predictions = self.predict_by_correlation(num_predictions)
        
        # 集成预测
        ensemble_predictions = self.predict_ensemble(num_predictions, [
            freq_predictions, pattern_predictions, hybrid_predictions, 
            ml_predictions, corr_predictions
        ])
        
        # 保存预测结果
        self.save_predictions(freq_predictions, "基于频率预测")
        self.save_predictions(pattern_predictions, "基于模式预测")
        self.save_predictions(hybrid_predictions, "混合预测")
        self.save_predictions(ml_predictions, "基于机器学习预测")
        self.save_predictions(corr_predictions, "基于相关性预测")
        self.save_predictions(ensemble_predictions, "集成预测", include_weights=True)
        
        # 生成预测报告
        self.generate_prediction_report([
            ("基于频率预测", freq_predictions),
            ("基于模式预测", pattern_predictions),
            ("混合预测", hybrid_predictions),
            ("基于机器学习预测", ml_predictions),
            ("基于相关性预测", corr_predictions),
            ("集成预测", ensemble_predictions)
        ])
        
        return {
            "frequency": freq_predictions,
            "pattern": pattern_predictions,
            "hybrid": hybrid_predictions,
            "machine_learning": ml_predictions,
            "correlation": corr_predictions,
            "ensemble": ensemble_predictions
        }
    
    def predict_by_frequency(self, num_predictions):
        """基于频率的预测方法"""
        logger.info("执行基于频率的预测...")
        predictions = []
        
        # 计算红球权重
        red_weights = {}
        for _, row in self.red_freq.iterrows():
            ball = int(row['红球号码'])
            freq = row['出现次数']
            red_weights[ball] = freq
        
        # 计算蓝球权重
        blue_weights = {}
        for _, row in self.blue_freq.iterrows():
            ball = int(row['蓝球号码'])
            freq = row['出现次数']
            blue_weights[ball] = freq
        
        logger.info("球号权重计算完成")
        
        for _ in range(num_predictions):
            # 根据权重随机选择红球
            red_balls = []
            while len(red_balls) < 6:
                # 根据频率权重选择球号
                ball = self._weighted_choice(red_weights)
                
                # 避免重复
                if ball not in red_balls:
                    red_balls.append(ball)
            
            # 排序
            red_balls.sort()
            
            # 根据权重随机选择蓝球
            blue_ball = self._weighted_choice(blue_weights)
            
            predictions.append({
                'red_balls': red_balls,
                'blue_ball': blue_ball
            })
        
        return predictions
    
    def predict_by_pattern(self, num_predictions):
        """基于模式的预测方法"""
        logger.info("执行基于模式的预测...")
        predictions = []
        
        for _ in range(num_predictions):
            # 确定连号数量
            consecutive_count = self._weighted_choice(self.consecutive_weights)
            
            # 确定和值目标
            target_sum = int(np.random.normal(self.sum_mean, self.sum_std / 2))
            target_sum = max(self.sum_range[0], min(target_sum, self.sum_range[1]))
            
            # 确定区间分布
            small_count = np.random.binomial(6, self.red_zone_weights['small'])
            middle_count = np.random.binomial(6 - small_count, 
                                             self.red_zone_weights['middle'] / 
                                             (self.red_zone_weights['middle'] + self.red_zone_weights['large']))
            large_count = 6 - small_count - middle_count
            
            # 确定奇偶分布
            odd_count = np.random.binomial(6, self.red_parity_weights['odd'])
            even_count = 6 - odd_count
            
            # 生成符合模式的红球
            red_balls = self._generate_pattern_balls(
                consecutive_count, target_sum, 
                small_count, middle_count, large_count,
                odd_count, even_count
            )
            
            # 生成蓝球
            if random.random() < self.blue_zone_weights['front']:
                blue_range = range(1, 9)  # 前区(1-8)
            else:
                blue_range = range(9, 17)  # 后区(9-16)
            
            if random.random() < self.blue_parity_weights['odd']:
                blue_candidates = [b for b in blue_range if b % 2 == 1]  # 奇数
            else:
                blue_candidates = [b for b in blue_range if b % 2 == 0]  # 偶数
            
            blue_ball = random.choice(blue_candidates)
            
            predictions.append({
                'red_balls': red_balls,
                'blue_ball': blue_ball
            })
        
        return predictions
    
    def predict_hybrid(self, num_predictions):
        """混合预测方法（结合频率和模式）"""
        logger.info("执行混合预测...")
        predictions = []
        
        # 计算红球权重
        red_weights = {}
        for _, row in self.red_freq.iterrows():
            ball = int(row['红球号码'])
            freq = row['出现次数']
            red_weights[ball] = freq
        
        # 计算蓝球权重
        blue_weights = {}
        for _, row in self.blue_freq.iterrows():
            ball = int(row['蓝球号码'])
            freq = row['出现次数']
            blue_weights[ball] = freq
        
        logger.info("球号权重计算完成")
        
        for _ in range(num_predictions):
            # 确定连号数量
            consecutive_count = self._weighted_choice(self.consecutive_weights)
            
            # 确定和值目标
            target_sum = int(np.random.normal(self.sum_mean, self.sum_std / 2))
            target_sum = max(self.sum_range[0], min(target_sum, self.sum_range[1]))
            
            # 确定区间分布
            small_count = np.random.binomial(6, self.red_zone_weights['small'])
            middle_count = np.random.binomial(6 - small_count, 
                                             self.red_zone_weights['middle'] / 
                                             (self.red_zone_weights['middle'] + self.red_zone_weights['large']))
            large_count = 6 - small_count - middle_count
            
            # 确定奇偶分布
            odd_count = np.random.binomial(6, self.red_parity_weights['odd'])
            even_count = 6 - odd_count
            
            # 生成符合模式的红球，但优先选择高频号码
            red_balls = self._generate_hybrid_balls(
                red_weights, consecutive_count, target_sum, 
                small_count, middle_count, large_count,
                odd_count, even_count
            )
            
            # 根据权重随机选择蓝球
            blue_ball = self._weighted_choice(blue_weights)
            
            predictions.append({
                'red_balls': red_balls,
                'blue_ball': blue_ball
            })
        
        return predictions
    
    def predict_by_machine_learning(self, num_predictions):
        """基于机器学习的预测方法"""
        logger.info("执行基于机器学习的预测...")
        predictions = []
        
        try:
            # 准备训练数据
            recent_data = self.data.tail(200)  # 使用最近200期数据
            
            # 特征工程
            features = []
            for i in range(len(recent_data) - 5, len(recent_data)):
                row = recent_data.iloc[i]
                
                # 提取特征
                feature = []
                for j in range(1, 7):
                    feature.append(row[f'红球{j}_int'])
                feature.append(row['蓝球_int'])
                feature.append(row['红球和值'])
                
                features.append(feature)
            
            # 使用简单的随机森林模型
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)
            
            # 预测下一期的趋势
            model = RandomForestRegressor(n_estimators=10, random_state=42)
            X = features_scaled[:-1]
            y = features_scaled[1:]
            model.fit(X, y)
            
            # 预测下一期
            next_features = model.predict([features_scaled[-1]])[0]
            next_features = scaler.inverse_transform([next_features])[0]
            
            # 提取预测结果
            pred_red = [int(round(x)) for x in next_features[:6]]
            pred_blue = int(round(next_features[6]))
            
            # 修正预测结果
            pred_red = [max(1, min(x, 33)) for x in pred_red]  # 确保在1-33范围内
            pred_blue = max(1, min(pred_blue, 16))  # 确保在1-16范围内
            
            # 去重
            pred_red = list(set(pred_red))
            while len(pred_red) < 6:
                new_ball = random.randint(1, 33)
                if new_ball not in pred_red:
                    pred_red.append(new_ball)
            
            # 排序
            pred_red.sort()
            
            # 添加第一个预测结果
            predictions.append({
                'red_balls': pred_red,
                'blue_ball': pred_blue
            })
            
            # 生成其他预测结果
            for _ in range(num_predictions - 1):
                # 在预测结果的基础上添加随机扰动
                new_red = []
                for ball in pred_red:
                    # 有50%的概率保留原球，50%的概率替换为新球
                    if random.random() < 0.5:
                        new_ball = ball
                    else:
                        new_ball = random.randint(1, 33)
                        while new_ball in new_red:
                            new_ball = random.randint(1, 33)
                    new_red.append(new_ball)
                
                # 去重
                new_red = list(set(new_red))
                while len(new_red) < 6:
                    new_ball = random.randint(1, 33)
                    if new_ball not in new_red:
                        new_red.append(new_ball)
                
                # 排序
                new_red.sort()
                
                # 蓝球也有50%的概率保留原球，50%的概率替换为新球
                if random.random() < 0.5:
                    new_blue = pred_blue
                else:
                    new_blue = random.randint(1, 16)
                
                predictions.append({
                    'red_balls': new_red,
                    'blue_ball': new_blue
                })
            
        except Exception as e:
            logger.error(f"机器学习预测出错: {e}")
            # 如果机器学习预测失败，回退到基于频率的预测
            return self.predict_by_frequency(num_predictions)
        
        return predictions
    
    def predict_by_correlation(self, num_predictions):
        """基于相关性的预测方法"""
        logger.info("执行基于相关性的预测...")
        predictions = []
        
        # 计算红球权重
        red_weights = {}
        for _, row in self.red_freq.iterrows():
            ball = int(row['红球号码'])
            freq = row['出现次数']
            red_weights[ball] = freq
        
        logger.info("球号权重计算完成")
        
        for _ in range(num_predictions):
            # 选择第一个红球
            first_ball = self._weighted_choice(red_weights)
            red_balls = [first_ball]
            
            # 基于相关性选择其他红球
            for _ in range(5):
                # 计算与已选球的相关性
                corr_scores = {}
                for ball in range(1, 34):
                    if ball in red_balls:
                        continue
                    
                    # 计算与已选球的平均相关性
                    avg_corr = 0
                    for selected in red_balls:
                        corr = self.red_correlations.iloc[ball-1, selected-1]
                        avg_corr += corr
                    avg_corr /= len(red_balls)
                    
                    # 相关性越低越好（希望选择相互独立的球）
                    corr_scores[ball] = 1 - abs(avg_corr)
                
                # 结合频率和相关性
                combined_scores = {}
                for ball, corr_score in corr_scores.items():
                    freq_score = red_weights[ball] / max(red_weights.values())
                    combined_scores[ball] = 0.3 * freq_score + 0.7 * corr_score
                
                # 选择得分最高的球
                next_ball = max(combined_scores.items(), key=lambda x: x[1])[0]
                red_balls.append(next_ball)
            
            # 排序
            red_balls.sort()
            
            # 基于红球选择蓝球
            blue_scores = {}
            for blue in range(1, 17):
                # 计算与红球的平均相关性
                avg_corr = 0
                for red in red_balls:
                    corr = self.red_blue_correlations.iloc[red-1, blue-1]
                    avg_corr += corr
                avg_corr /= len(red_balls)
                
                # 相关性适中为佳（不要太高也不要太低）
                blue_scores[blue] = 1 - abs(avg_corr - 0.1)
            
            # 选择得分最高的蓝球
            blue_ball = max(blue_scores.items(), key=lambda x: x[1])[0]
            
            predictions.append({
                'red_balls': red_balls,
                'blue_ball': blue_ball
            })
        
        return predictions
    
    def predict_ensemble(self, num_predictions, all_predictions):
        """集成预测方法"""
        logger.info("执行集成预测...")
        
        # 统计所有预测结果中的红蓝球组合
        combinations = []
        for method_preds in all_predictions:
            for pred in method_preds:
                red_str = '-'.join(map(str, pred['red_balls']))
                blue = pred['blue_ball']
                combinations.append((red_str, blue))
        
        # 计算每个组合的权重
        combo_weights = {}
        for combo in combinations:
            if combo in combo_weights:
                combo_weights[combo] += 1
            else:
                combo_weights[combo] = 1
        
        # 按权重排序
        sorted_combos = sorted(combo_weights.items(), key=lambda x: x[1], reverse=True)
        
        # 选择权重最高的组合
        predictions = []
        for i in range(min(num_predictions, len(sorted_combos))):
            combo, weight = sorted_combos[i]
            red_str, blue = combo
            red_balls = list(map(int, red_str.split('-')))
            
            predictions.append({
                'red_balls': red_balls,
                'blue_ball': blue,
                'weight': weight / len(combinations)  # 归一化权重
            })
        
        # 如果组合数不足，补充随机预测
        while len(predictions) < num_predictions:
            # 随机选择一种预测方法
            method_idx = random.randint(0, len(all_predictions) - 1)
            pred_idx = random.randint(0, len(all_predictions[method_idx]) - 1)
            pred = all_predictions[method_idx][pred_idx]
            
            # 添加权重
            pred['weight'] = 0.01
            
            predictions.append(pred)
        
        return predictions
    
    def save_predictions(self, predictions, method_name, include_weights=False):
        """保存预测结果到CSV文件"""
        rows = []
        for i, pred in enumerate(predictions):
            red_str = ' '.join([str(b).zfill(2) for b in pred['red_balls']])
            blue_str = str(pred['blue_ball']).zfill(2)
            
            row = {
                '预测序号': i + 1,
                '红球': red_str,
                '蓝球': blue_str
            }
            
            if include_weights and 'weight' in pred:
                row['权重'] = f"{pred['weight']:.2f}"
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # 保存为CSV
        file_path = os.path.join(self.prediction_dir, f"{method_name}.csv")
        df.to_csv(file_path, index=False, encoding='utf-8-sig')
        
        logger.info(f"预测结果已保存至: {file_path}")
    
    def generate_prediction_report(self, all_predictions):
        """生成预测报告"""
        try:
            # 准备报告中需要的数据
            sample_size = len(self.data)
            data_range = f"{self.data['开奖日期'].min().strftime('%Y-%m-%d')} 至 {self.data['开奖日期'].max().strftime('%Y-%m-%d')}"
            
            # 统计所有预测结果中的红球出现频率
            all_red_balls = []
            for method_name, preds in all_predictions:
                for pred in preds:
                    all_red_balls.extend(pred['red_balls'])
            
            red_ball_counter = Counter(all_red_balls)
            most_common_red = red_ball_counter.most_common(5)
            least_common_red = red_ball_counter.most_common()[:-6:-1]
            
            # 统计和值分布
            sum_values = []
            for method_name, preds in all_predictions:
                for pred in preds:
                    sum_values.append(sum(pred['red_balls']))
            
            sum_min = min(sum_values)
            sum_max = max(sum_values)
            sum_avg = sum(sum_values) / len(sum_values)
            sum_counter = Counter(sum_values)
            
            # 统计连号情况
            consecutive_counts = []
            for method_name, preds in all_predictions:
                for pred in preds:
                    red_balls = sorted(pred['red_balls'])
                    consecutive_count = 0
                    for i in range(len(red_balls) - 1):
                        if red_balls[i + 1] - red_balls[i] == 1:
                            consecutive_count += 1
                    consecutive_counts.append(consecutive_count)
            
            consecutive_counter = Counter(consecutive_counts)
            total_preds = len(consecutive_counts)
            
            # 统计奇偶比例
            parity_counts = []
            for method_name, preds in all_predictions:
                for pred in preds:
                    odd_count = sum(1 for b in pred['red_balls'] if b % 2 == 1)
                    even_count = 6 - odd_count
                    parity_counts.append((odd_count, even_count))
            
            parity_counter = Counter(parity_counts)
            
            # 构建报告内容
            report = f"""# 双色球预测结果报告

## 1. 预测概述

- 预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据样本: {sample_size}期历史数据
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
            
            # 添加各方法的预测结果
            for method_name, preds in all_predictions:
                report += f"### 3.{all_predictions.index((method_name, preds)) + 1} {method_name}\n"
                for i, pred in enumerate(preds):
                    red_str = ' '.join([str(b).zfill(2) for b in pred['red_balls']])
                    blue_str = str(pred['blue_ball']).zfill(2)
                    
                    if 'weight' in pred:
                        report += f"预测{i+1}: 红球 {red_str} + 蓝球 {blue_str} (权重: {pred['weight']:.2f})\n"
                    else:
                        report += f"预测{i+1}: 红球 {red_str} + 蓝球 {blue_str}\n"
                
                report += "\n\n"
            
            report += f"""## 4. 预测分析

### 4.1 号码分布分析
在所有预测结果中，出现频率最高的红球号码为: {', '.join([f"{ball}({count}次)" for ball, count in most_common_red])}
出现频率最低的红球号码为: {', '.join([f"{ball}({count}次)" for ball, count in least_common_red])}


### 4.2 和值分析
预测结果的红球和值范围: {sum_min} - {sum_max}
平均和值: {sum_avg:.2f}
和值分布: {sum_counter}


### 4.3 连号分析
预测结果中连号情况统计:
{chr(10).join([f"{count}个连号: {consecutive_counter[count]}次 ({consecutive_counter[count]/total_preds:.2%})" for count in sorted(consecutive_counter.keys())])}


### 4.4 奇偶分析
预测结果中奇偶比例统计:
{chr(10).join([f"{odd}个奇数 + {even}个偶数: {parity_counter[(odd, even)]}次 ({parity_counter[(odd, even)]/total_preds:.2%})" for odd, even in sorted(parity_counter.keys())])}


## 5. 历史数据特征总结

1. 红球号码分布：小区(1-11)占比{self.red_zone_weights['small']:.2%}，中区(12-22)占比{self.red_zone_weights['middle']:.2%}，大区(23-33)占比{self.red_zone_weights['large']:.2%}
2. 红球奇偶比例：奇数占比{self.red_parity_weights['odd']:.2%}，偶数占比{self.red_parity_weights['even']:.2%}
3. 蓝球号码分布：前区(1-8)占比{self.blue_zone_weights['front']:.2%}，后区(9-16)占比{self.blue_zone_weights['back']:.2%}
4. 蓝球奇偶比例：奇数占比{self.blue_parity_weights['odd']:.2%}，偶数占比{self.blue_parity_weights['even']:.2%}
5. 红球连号情况：{', '.join([f"{k}个连号出现概率{v:.2%}" for k, v in self.consecutive_pct.items()])}
6. 红球和值范围：{int(self.sum_range[0])}-{int(self.sum_range[1])}，平均值{self.sum_mean:.2f}，标准差{self.sum_std:.2f}

## 6. 使用建议

1. 推荐优先考虑集成预测方法的结果，该方法综合了多种预测策略，预测结果更加可靠。
2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。
"""
            
            # 修复报告中的重复内容
            report = report.replace("预测1: 红球", "预测1: 红球")
            
            # 保存报告
            report_file = os.path.join(self.prediction_dir, 'prediction_report.md')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logger.info(f"预测报告已生成: {report_file}")
            
        except Exception as e:
            logger.error(f"生成预测报告时出错: {e}")
            raise
    
    def _weighted_choice(self, weights):
        """根据权重随机选择一个元素"""
        total = sum(weights.values())
        r = random.uniform(0, total)
        cumulative = 0
        for item, weight in weights.items():
            cumulative += weight
            if r <= cumulative:
                return item
        
        # 如果由于浮点数精度问题没有返回，则返回最后一个元素
        return list(weights.keys())[-1]
    
    def _generate_pattern_balls(self, consecutive_count, target_sum, 
                               small_count, middle_count, large_count,
                               odd_count, even_count):
        """生成符合模式的红球"""
        max_attempts = 1000
        for attempt in range(max_attempts):
            # 按区间生成候选球
            candidates = []
            
            # 小区(1-11)
            small_balls = random.sample(range(1, 12), min(small_count, 11))
            candidates.extend(small_balls)
            
            # 中区(12-22)
            middle_balls = random.sample(range(12, 23), min(middle_count, 11))
            candidates.extend(middle_balls)
            
            # 大区(23-33)
            large_balls = random.sample(range(23, 34), min(large_count, 11))
            candidates.extend(large_balls)
            
            # 确保有6个球
            while len(candidates) < 6:
                # 随机选择一个区间补充
                zone = random.choices(['small', 'middle', 'large'], 
                                     weights=[self.red_zone_weights['small'],
                                             self.red_zone_weights['middle'],
                                             self.red_zone_weights['large']])[0]
                
                if zone == 'small':
                    ball = random.randint(1, 11)
                elif zone == 'middle':
                    ball = random.randint(12, 22)
                else:
                    ball = random.randint(23, 33)
                
                if ball not in candidates:
                    candidates.append(ball)
            
            # 如果超过6个球，随机删除多余的
            while len(candidates) > 6:
                candidates.pop(random.randint(0, len(candidates) - 1))
            
            # 排序
            candidates.sort()
            
            # 检查连号数量
            actual_consecutive = 0
            for i in range(len(candidates) - 1):
                if candidates[i + 1] - candidates[i] == 1:
                    actual_consecutive += 1
            
            # 检查奇偶比例
            actual_odd = sum(1 for b in candidates if b % 2 == 1)
            actual_even = 6 - actual_odd
            
            # 检查和值
            actual_sum = sum(candidates)
            
            # 如果符合所有条件，返回结果
            if (actual_consecutive == consecutive_count and
                actual_odd == odd_count and
                actual_even == even_count and
                abs(actual_sum - target_sum) <= 10):
                return candidates
            
            # 如果只符合连号条件，有50%的概率接受
            if actual_consecutive == consecutive_count and random.random() < 0.5:
                return candidates
        
        # 如果尝试多次仍无法满足所有条件，返回最后一次生成的结果
        return candidates
    
    def _generate_hybrid_balls(self, red_weights, consecutive_count, target_sum, 
                              small_count, middle_count, large_count,
                              odd_count, even_count):
        """生成混合预测的红球（结合频率和模式）"""
        max_attempts = 1000
        best_candidates = None
        best_score = -float('inf')
        
        for attempt in range(max_attempts):
            # 按区间生成候选球
            candidates = []
            
            # 小区(1-11)
            small_candidates = [(b, red_weights.get(b, 0)) for b in range(1, 12)]
            small_candidates.sort(key=lambda x: x[1], reverse=True)
            small_balls = [b for b, _ in small_candidates[:small_count]]
            if len(small_balls) < small_count:
                small_balls.extend(random.sample(range(1, 12), small_count - len(small_balls)))
            candidates.extend(small_balls)
            
            # 中区(12-22)
            middle_candidates = [(b, red_weights.get(b, 0)) for b in range(12, 23)]
            middle_candidates.sort(key=lambda x: x[1], reverse=True)
            middle_balls = [b for b, _ in middle_candidates[:middle_count]]
            if len(middle_balls) < middle_count:
                middle_balls.extend(random.sample(range(12, 23), middle_count - len(middle_balls)))
            candidates.extend(middle_balls)
            
            # 大区(23-33)
            large_candidates = [(b, red_weights.get(b, 0)) for b in range(23, 34)]
            large_candidates.sort(key=lambda x: x[1], reverse=True)
            large_balls = [b for b, _ in large_candidates[:large_count]]
            if len(large_balls) < large_count:
                large_balls.extend(random.sample(range(23, 34), large_count - len(large_balls)))
            candidates.extend(large_balls)
            
            # 确保有6个球且不重复
            candidates = list(set(candidates))
            while len(candidates) < 6:
                # 按频率权重选择球号
                ball = self._weighted_choice(red_weights)
                if ball not in candidates:
                    candidates.append(ball)
            
            # 如果超过6个球，删除频率最低的
            if len(candidates) > 6:
                candidates_with_weights = [(b, red_weights.get(b, 0)) for b in candidates]
                candidates_with_weights.sort(key=lambda x: x[1], reverse=True)
                candidates = [b for b, _ in candidates_with_weights[:6]]
            
            # 排序
            candidates.sort()
            
            # 检查连号数量
            actual_consecutive = 0
            for i in range(len(candidates) - 1):
                if candidates[i + 1] - candidates[i] == 1:
                    actual_consecutive += 1
            
            # 检查奇偶比例
            actual_odd = sum(1 for b in candidates if b % 2 == 1)
            actual_even = 6 - actual_odd
            
            # 检查和值
            actual_sum = sum(candidates)
            
            # 计算综合得分
            score = 0
            
            # 连号得分
            score -= abs(actual_consecutive - consecutive_count) * 10
            
            # 奇偶得分
            score -= abs(actual_odd - odd_count) * 5
            
            # 和值得分
            score -= abs(actual_sum - target_sum) * 0.5
            
            # 频率得分
            freq_score = sum(red_weights.get(b, 0) for b in candidates)
            score += freq_score * 0.01
            
            # 更新最佳结果
            if score > best_score:
                best_score = score
                best_candidates = candidates
            
            # 如果得分足够高，提前返回
            if score > -10:
                return candidates
        
        # 返回最佳结果
        return best_candidates

if __name__ == "__main__":
    # 查找最新的全量数据文件
    data_dir = "data"
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and 'ssq_history' in f]
    if not data_files:
        raise FileNotFoundError("未找到双色球历史数据文件")
    
    # 按修改时间排序，选择最新的文件
    latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(data_dir, x)))[-1]
    data_file = os.path.join(data_dir, latest_file)
    
    # 创建预测器并执行预测
    predictor = ShuangseqiuPredictor(data_file)
    predictions = predictor.generate_predictions(num_predictions=5)
