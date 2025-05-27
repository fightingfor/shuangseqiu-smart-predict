#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球预测算法设计
基于历史数据分析结果，设计双色球预测算法框架
"""

import os
import pandas as pd
import numpy as np
import random
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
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
        print(f"成功加载数据，共 {len(self.df)} 条记录")
        
        # 数据预处理
        self.preprocess_data()
        
        # 初始化预测参数
        self.initialize_parameters()
    
    def preprocess_data(self):
        """数据预处理"""
        # 确保期号为字符串类型
        self.df['期号'] = self.df['期号'].astype(str)
        
        # 确保红球和蓝球为字符串类型，并补齐前导零
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.zfill(2)
        
        if '蓝球' in self.df.columns:
            self.df['蓝球'] = self.df['蓝球'].astype(str).str.zfill(2)
        
        print("数据预处理完成")
    
    def initialize_parameters(self):
        """初始化预测参数"""
        # 红球参数
        self.red_balls_range = list(range(1, 34))  # 红球范围1-33
        self.red_balls_count = 6  # 需要选择6个红球
        
        # 蓝球参数
        self.blue_balls_range = list(range(1, 17))  # 蓝球范围1-16
        self.blue_balls_count = 1  # 需要选择1个蓝球
        
        # 红球分区权重
        self.red_zone_weights = {
            'small': 0.38,  # 小区(1-11)权重
            'middle': 0.32,  # 中区(12-22)权重
            'large': 0.30   # 大区(23-33)权重
        }
        
        # 红球奇偶权重
        self.red_parity_weights = {
            'odd': 0.54,  # 奇数权重
            'even': 0.46  # 偶数权重
        }
        
        # 蓝球分区权重
        self.blue_zone_weights = {
            'front': 0.43,  # 前区(1-8)权重
            'back': 0.57    # 后区(9-16)权重
        }
        
        # 蓝球奇偶权重
        self.blue_parity_weights = {
            'odd': 0.57,  # 奇数权重
            'even': 0.43  # 偶数权重
        }
        
        # 连号参数
        self.consecutive_weights = {
            0: 0.37,  # 0个连号的权重
            1: 0.40,  # 1个连号的权重
            2: 0.20,  # 2个连号的权重
            3: 0.03   # 3个连号的权重
        }
        
        # 和值参数
        self.sum_range = (49, 140)  # 和值范围
        self.sum_mean = 97.5  # 和值均值
        self.sum_std = 21.39  # 和值标准差
        
        print("预测参数初始化完成")
    
    def calculate_ball_weights(self):
        """计算球号权重"""
        # 计算红球频率
        red_balls = []
        for i in range(1, 7):
            col = f'红球{i}'
            if col in self.df.columns:
                red_balls.extend([int(ball) for ball in self.df[col]])
        
        red_counter = Counter(red_balls)
        total_red = sum(red_counter.values())
        
        # 计算红球权重
        self.red_weights = {}
        for ball in range(1, 34):
            # 基础权重（频率）
            freq_weight = red_counter.get(ball, 0) / total_red if total_red else 1/33
            
            # 分区权重
            if 1 <= ball <= 11:
                zone_weight = self.red_zone_weights['small']
            elif 12 <= ball <= 22:
                zone_weight = self.red_zone_weights['middle']
            else:
                zone_weight = self.red_zone_weights['large']
            
            # 奇偶权重
            parity_weight = self.red_parity_weights['odd'] if ball % 2 == 1 else self.red_parity_weights['even']
            
            # 综合权重
            self.red_weights[ball] = 0.5 * freq_weight + 0.3 * zone_weight + 0.2 * parity_weight
        
        # 计算蓝球频率
        if '蓝球' in self.df.columns:
            blue_balls = [int(ball) for ball in self.df['蓝球']]
            blue_counter = Counter(blue_balls)
            total_blue = sum(blue_counter.values())
            
            # 计算蓝球权重
            self.blue_weights = {}
            for ball in range(1, 17):
                # 基础权重（频率）
                freq_weight = blue_counter.get(ball, 0) / total_blue if total_blue else 1/16
                
                # 分区权重
                if 1 <= ball <= 8:
                    zone_weight = self.blue_zone_weights['front']
                else:
                    zone_weight = self.blue_zone_weights['back']
                
                # 奇偶权重
                parity_weight = self.blue_parity_weights['odd'] if ball % 2 == 1 else self.blue_parity_weights['even']
                
                # 综合权重
                self.blue_weights[ball] = 0.5 * freq_weight + 0.3 * zone_weight + 0.2 * parity_weight
        
        print("球号权重计算完成")
    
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
    
    def predict_frequency_based(self, num_predictions=5):
        """基于频率的预测方法"""
        print("执行基于频率的预测...")
        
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
        print("执行基于模式的预测...")
        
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
                    
                    # 验证是否符合要求
                    if (actual_consecutive == target_consecutive and 
                        self.sum_range[0] <= sum_value <= self.sum_range[1]):
                        valid_combination = True
                        break
                
                if valid_combination:
                    # 随机选择蓝球
                    blue_ball = random.randint(1, 16)
                    
                    # 添加预测结果
                    predictions.append({
                        '红球': sorted(red_balls),
                        '蓝球': blue_ball
                    })
        
        return predictions
    
    def predict_hybrid(self, num_predictions=5):
        """混合预测方法"""
        print("执行混合预测...")
        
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
                
                # 验证是否符合要求
                if (actual_consecutive == target_consecutive and 
                    self.sum_range[0] <= sum_value <= self.sum_range[1]):
                    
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
        print("执行基于机器学习的预测...")
        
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
            print("数据量不足，无法进行机器学习预测")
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
    
    def generate_predictions(self, num_predictions=5):
        """生成预测结果"""
        print(f"开始生成 {num_predictions} 组双色球预测...")
        
        # 使用不同的预测方法
        freq_predictions = self.predict_frequency_based(num_predictions)
        pattern_predictions = self.predict_pattern_based(num_predictions)
        hybrid_predictions = self.predict_hybrid(num_predictions)
        ml_predictions = self.predict_machine_learning(num_predictions)
        
        # 合并预测结果
        all_predictions = {
            '基于频率的预测': freq_predictions,
            '基于模式的预测': pattern_predictions,
            '混合预测': hybrid_predictions,
            '基于机器学习的预测': ml_predictions
        }
        
        # 保存预测结果
        self.save_predictions(all_predictions)
        
        # 返回混合预测结果作为最终推荐
        return hybrid_predictions
    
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
                rows.append(row)
            
            # 保存为CSV
            method_name = method.replace(' ', '_').replace('的', '')
            df = pd.DataFrame(rows)
            csv_file = os.path.join(self.output_dir, f"{method_name}.csv")
            df.to_csv(csv_file, index=False)
            print(f"预测结果已保存至: {csv_file}")
        
        # 生成预测报告
        self.generate_prediction_report(all_predictions)
    
    def generate_prediction_report(self, all_predictions):
        """生成预测报告"""
        report_content = """# 双色球预测结果报告

## 1. 预测方法说明

本预测系统采用了四种不同的预测方法：

### 1.1 基于频率的预测
该方法主要考虑历史数据中各号码的出现频率，结合区间分布和奇偶特征，按权重随机选择号码。

### 1.2 基于模式的预测
该方法重点关注历史数据中的号码模式，如连号情况、和值分布等，生成符合历史模式特征的号码组合。

### 1.3 混合预测
该方法综合考虑频率特征和模式特征，在保证号码组合符合历史模式的同时，优先选择高频号码。

### 1.4 基于机器学习的预测
该方法使用简单的机器学习算法，基于历史数据的时间序列特征进行预测，并添加一定的随机性。

## 2. 预测结果

### 2.1 基于频率的预测
{freq_predictions}

### 2.2 基于模式的预测
{pattern_predictions}

### 2.3 混合预测（推荐）
{hybrid_predictions}

### 2.4 基于机器学习的预测
{ml_predictions}

## 3. 预测分析

### 3.1 号码分布分析
{distribution_analysis}

### 3.2 和值分析
{sum_analysis}

### 3.3 连号分析
{consecutive_analysis}

## 4. 使用建议

1. 推荐优先考虑混合预测方法的结果，该方法综合了频率和模式特征，预测结果更加均衡。
2. 不同预测方法各有侧重，可以根据个人偏好选择不同的预测结果。
3. 本预测仅供参考，彩票购买存在风险，请理性投注。
4. 建议将预测结果与个人经验结合，适当调整后再进行投注。
5. 定期更新历史数据，以提高预测准确性。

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
        
        # 连号分析
        consecutive_counts = []
        for method, predictions in all_predictions.items():
            for pred in predictions:
                consecutive_counts.append(self.check_consecutive_numbers(pred['红球']))
        
        consecutive_counter = Counter(consecutive_counts)
        consecutive_analysis = "预测结果中连号情况统计:\n"
        for count, freq in sorted(consecutive_counter.items()):
            consecutive_analysis += f"{count}个连号: {freq}次\n"
        
        # 填充报告模板
        report_content = report_content.format(
            freq_predictions=freq_predictions_text,
            pattern_predictions=pattern_predictions_text,
            hybrid_predictions=hybrid_predictions_text,
            ml_predictions=ml_predictions_text,
            distribution_analysis=distribution_analysis,
            sum_analysis=sum_analysis,
            consecutive_analysis=consecutive_analysis
        )
        
        # 保存报告
        report_file = os.path.join(self.output_dir, 'prediction_report.md')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"预测报告已生成: {report_file}")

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
        
        # 创建预测器并生成预测
        predictor = ShuangseqiuPredictor(data_file)
        predictions = predictor.generate_predictions(num_predictions=5)
