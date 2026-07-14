#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
动态权重集成预测器
基于历史准确率动态调整算法权重的集成预测系统
"""

import pandas as pd
import numpy as np
import logging
import json
import os
from datetime import datetime
from collections import Counter
from prediction_algorithm_final import ShuangseqiuPredictor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("dynamic_ensemble.log")
    ]
)
logger = logging.getLogger(__name__)

class DynamicEnsemblePredictor:
    def __init__(self, use_dynamic_weights=True, weight_source='auto'):
        """
        初始化动态集成预测器
        
        Args:
            use_dynamic_weights: 是否使用动态权重
            weight_source: 权重来源 ('auto': 自动计算, 'file': 从文件加载, 'manual': 手动设置)
        """
        self.use_dynamic_weights = use_dynamic_weights
        self.weight_source = weight_source
        self.predictor = ShuangseqiuPredictor()
        self.results_dir = "dynamic_ensemble_results"
        self.weights_dir = "algorithm_weights"
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.weights_dir, exist_ok=True)
        
        # 算法列表
        self.algorithms = [
            ('frequency', 'predict_frequency_based'),
            ('pattern', 'predict_pattern_based'),
            ('hybrid', 'predict_hybrid'),
            ('ml', 'predict_ml_based'),
            ('correlation', 'predict_correlation_based')
        ]
        
        # 初始化权重
        self.algorithm_weights = self.initialize_weights()
        
    def initialize_weights(self):
        """初始化算法权重"""
        if self.weight_source == 'auto':
            # 自动计算权重（运行回测）
            if self.use_dynamic_weights:
                return self.auto_calculate_weights()
            else:
                # 使用等权重
                return {algo: 1.0/len(self.algorithms) for algo, _ in self.algorithms}
        elif self.weight_source == 'file':
            # 从文件加载权重
            return self.load_weights_from_file()
        else:
            # 手动设置权重（使用默认值）
            return {
                'frequency': 0.2,
                'pattern': 0.15,
                'hybrid': 0.2,
                'ml': 0.25,
                'correlation': 0.2
            }
    
    def auto_calculate_weights(self):
        """基于回测结果自动计算权重"""
        logger.info("正在自动计算算法权重...")
        
        # 尝试加载已有的回测结果
        backtest_dir = "backtest_results"
        backtest_files = [f for f in os.listdir(backtest_dir) if f.startswith("backtest_results_") and f.endswith(".json")]
        
        if backtest_files:
            # 使用最新的回测结果
            latest_file = sorted(backtest_files)[-1]
            backtest_file = os.path.join(backtest_dir, latest_file)
            
            try:
                with open(backtest_file, 'r', encoding='utf-8') as f:
                    backtest_results = json.load(f)
                
                logger.info(f"使用已有回测结果: {backtest_file}")
                
                # 从回测结果计算权重
                weights = {}
                total_score = 0
                
                for algo_name, metrics in backtest_results.items():
                    # 综合评分 = 红球命中率 + 蓝球命中率 * 权重
                    score = (metrics['avg_red_matches'] / 6.0) + (metrics['avg_blue_matches'] * 0.5)
                    weights[algo_name] = score
                    total_score += score
                
                # 归一化
                normalized_weights = {k: v/total_score for k, v in weights.items()}
                
                # 只保留存在的算法
                final_weights = {}
                for algo, _ in self.algorithms:
                    if algo in normalized_weights:
                        final_weights[algo] = normalized_weights[algo]
                    else:
                        final_weights[algo] = 1.0 / len(self.algorithms)
                
                # 再次归一化
                total_final = sum(final_weights.values())
                final_weights = {k: v/total_final for k, v in final_weights.items()}
                
                logger.info("权重计算完成:")
                for algo, weight in sorted(final_weights.items(), key=lambda x: x[1], reverse=True):
                    logger.info(f"  {algo}: {weight * 100:.2f}%")
                
                return final_weights
                
            except Exception as e:
                logger.warning(f"加载回测结果失败: {e}，使用默认权重")
        
        # 如果没有回测结果或加载失败，使用默认权重
        return {algo: 0.2 for algo, _ in self.algorithms}
    
    def load_weights_from_file(self):
        """从文件加载权重"""
        weight_file = os.path.join(self.weights_dir, "current_weights.json")
        
        if os.path.exists(weight_file):
            try:
                with open(weight_file, 'r', encoding='utf-8') as f:
                    loaded_weights = json.load(f)
                
                logger.info(f"从文件加载权重: {weight_file}")
                for algo, weight in sorted(loaded_weights.items(), key=lambda x: x[1], reverse=True):
                    logger.info(f"  {algo}: {weight * 100:.2f}%")
                
                return loaded_weights
            except Exception as e:
                logger.warning(f"加载权重文件失败: {e}，使用默认权重")
        
        return {algo: 0.2 for algo, _ in self.algorithms}
    
    def save_weights_to_file(self):
        """保存权重到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        weight_file = os.path.join(self.weights_dir, f"weights_{timestamp}.json")
        
        with open(weight_file, 'w', encoding='utf-8') as f:
            json.dump(self.algorithm_weights, f, ensure_ascii=False, indent=2)
        
        # 同时保存为最新权重
        latest_file = os.path.join(self.weights_dir, "current_weights.json")
        with open(latest_file, 'w', encoding='utf-8') as f:
            json.dump(self.algorithm_weights, f, ensure_ascii=False, indent=2)
        
        logger.info(f"权重已保存到: {weight_file}")
    
    def get_weighted_predictions(self, num_predicitons=5):
        """获取加权预测结果"""
        logger.info("=" * 50)
        logger.info("开始动态权重集成预测")
        logger.info(f"使用动态权重: {self.use_dynamic_weights}")
        logger.info(f"权重来源: {self.weight_source}")
        logger.info("=" * 50)
        
        # 显示当前权重
        logger.info("当前算法权重:")
        total_weight = sum(self.algorithm_weights.values())
        for algo, weight in sorted(self.algorithm_weights.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {algo}: {weight * 100:.2f}%")
        
        logger.info(f"权重总和: {total_weight:.4f}")
        
        # 从各算法获取预测结果
        all_predictions = {}
        
        for algo_name, predicting_method in self.algorithms:
            try:
                method = getattr(self.predictor, predicting_method)
                predictions = method(num_predicitons=num_predicitons)
                
                if predictions:
                    all_predictions[algo_name] = predictions
                    logger.info(f"{algo_name} 算法生成 {len(predictions)} 组预测")
                
            except Exception as e:
                logger.warning(f"{algo_name} 算法预测失败: {e}")
                continue
        
        if not all_predictions:
            logger.error("没有获得任何预测结果")
            return []
        
        # 集成预测
        integrated_predictions = self.integrate_predictions_weighted(all_predictions, num_predicitons)
        
        # 保存结果
        self.save_prediction_results(integrated_predictions)
        
        return integrated_predictions
    
    def integrate_predictions_weighted(self, all_predictions, num_predictions):
        """基于权重的集成预测"""
        logger.info("开始加权集成预测...")
        
        # 创建预测组合池
        prediction_pool = []
        
        # 从每个算法的预测结果中，按权重采样
        for algo_name, predictions in all_predictions.items():
            weight = self.algorithm_weights.get(algo_name, 0)
            
            # 根据权重决定采样数量
            sample_count = max(1, int(num_predictions * weight * 3))  # 扩大采样池
            
            # 随机采样该算法的预测结果
            if len(predictions) >= sample_count:
                sampled = np.random.choice(predictions, size=sample_count, replace=False)
            else:
                sampled = predictions * (sample_count // len(predictions) + 1)
                sampled = sampled[:sample_count]
            
            # 为每个预测添加权重标签
            for prediction in sampled:
                prediction['_weight'] = weight
                prediction['_algorithm'] = algo_name
                prediction_pool.append(prediction)
        
        logger.info(f"预测组合池大小: {len(prediction_pool)}")
        
        # 基于权重和多样性选择最终预测
        final_predictions = []
        
        # 按权重排序预测
        prediction_pool_sorted = sorted(prediction_pool, key=lambda x: x['_weight'], reverse=True)
        
        # 贪心算法选择预测（考虑权重和多样性）
        while len(final_predictions) < num_predictions and prediction_pool_sorted:
            # 选择权重最高的预测
            best_prediction = prediction_pool_sorted.pop(0)
            
            # 检查与已选预测的相似度
            is_similar = False
            for existing_pred in final_predictions:
                similarity = self.calculate_prediction_similarity(
                    best_prediction['red_balls'], existing_pred['red_balls']
                )
                if similarity > 0.7:  # 相似度阈值
                    is_similar = True
                    break
            
            if not is_similar:
                # 清理内部字段
                final_pred = {
                    'red_balls': best_prediction['red_balls'],
                    'blue_ball': best_prediction['blue_ball']
                }
                final_predictions.append(final_pred)
        
        # 如果预测数量不足，添加一些随机预测
        if len(final_predictions) < num_predictions:
            logger.info(f"预测数量不足，添加随机预测补充...")
            remaining = num_predictions - len(final_predictions)
            
            # 从剩余池中选择
            for prediction in prediction_pool_sorted[:remaining]:
                final_pred = {
                    'red_balls': prediction['red_balls'],
                    'blue_ball': prediction['blue_ball']
                }
                final_predictions.append(final_pred)
        
        logger.info(f"最终生成 {len(final_predictions)} 组加权集成预测")
        
        return final_predictions
    
    def calculate_prediction_similarity(self, red_balls1, red_balls2):
        """计算两个预测红球组合的相似度"""
        set1 = set(red_balls1)
        set2 = set(red_balls2)
        
        if not set1 or not set2:
            return 0.0
        
        # 使用Jaccard相似度
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def save_prediction_results(self, predictions):
        """保存预测结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存为CSV
        csv_file = os.path.join(self.results_dir, f"dynamic_ensemble_{timestamp}.csv")
        
        prediction_data = []
        for i, pred in enumerate(predictions, 1):
            prediction_data.append({
                '排名': i,
                '红球': ' '.join(pred['red_balls']),
                '蓝球': pred['blue_ball'],
                '生成时间': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        df = pd.DataFrame(prediction_data)
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        logger.info(f"预测结果已保存到: {csv_file}")
        
        # 保存详细信息
        detail_file = os.path.join(self.results_dir, f"dynamic_ensemble_detail_{timestamp}.json")
        prediction_detail = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'use_dynamic_weights': self.use_dynamic_weights,
            'weight_source': self.weight_source,
            'algorithm_weights': self.algorithm_weights,
            'predictions': [
                {
                    'ranking': i,
                    'red_balls': pred['red_balls'],
                    'blue_ball': pred['blue_ball']
                }
                for i, pred in enumerate(predictions, 1)
            ]
        }
        
        with open(detail_file, 'w', encoding='utf-8') as f:
            json.dump(prediction_detail, f, ensure_ascii=False, indent=2)
        
        logger.info(f"详细预测信息已保存到: {detail_file}")
    
    def print_prediction_results(self, predictions):
        """打印预测结果"""
        print("\n" + "=" * 50)
        print("动态权重集成预测结果")
        print("=" * 50)
        
        for i, pred in enumerate(predictions, 1):
            red_balls_str = ' '.join(pred['red_balls'])
            print(f"\n预测 {i}:")
            print(f"  红球: {red_balls_str}")
            print(f"  蓝球: {pred['blue_ball']}")
            
            # 计算和值
            red_sum = sum(int(ball) for ball in pred['red_balls'])
            print(f"  和值: {red_sum}")
            
            # 计算奇偶比例
            odd_count = sum(1 for ball in pred['red_balls'] if int(ball) % 2 == 1)
            even_count = 6 - odd_count
            print(f"  奇偶比例: {odd_count}:{even_count}")
        
        print("=" * 50)
        
        # 显示算法权重
        print("\n当前算法权重:")
        for algo, weight in sorted(self.algorithm_weights.items(), key=lambda x: x[1], reverse=True):
            print(f"  {algo}: {weight * 100:.2f}%")
        
        print("=" * 50)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='动态权重集成预测器')
    parser.add_argument('--num_predictions', type=int, default=5, help='生成预测组数')
    parser.add_argument('--weight_source', type=str, default='auto', 
                        choices=['auto', 'file', 'manual'],
                        help='权重来源')
    parser.add_argument('--no_dynamic', action='store_true', help='禁用动态权重')
    
    args = parser.parse_args()
    
    # 创建预测器
    predictor = DynamicEnsemblePredictor(
        use_dynamic_weights=not args.no_dynamic,
        weight_source=args.weight_source
    )
    
    # 生成预测
    predictions = predictor.get_weighted_predictions(num_predicitons=args.num_predictions)
    
    # 打印结果
    predictor.print_prediction_results(predictions)
    
    logger.info("动态权重集成预测完成!")