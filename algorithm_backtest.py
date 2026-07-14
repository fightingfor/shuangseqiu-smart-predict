#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
算法历史准确率回测系统
对每种预测算法进行历史回测，计算准确率和表现指标
用于后续的动态权重调整
"""

import pandas as pd
import numpy as np
import logging
import json
import os
from datetime import datetime
from collections import Counter, defaultdict
from prediction_algorithm_final import ShuangseqiuPredictor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("algorithm_backtest.log")
    ]
)
logger = logging.getLogger(__name__)

class AlgorithmBacktester:
    def __init__(self, backtest_periods=100):
        """
        初始化回测系统
        
        Args:
            backtest_periods: 回测期数，默认100期
        """
        self.backtest_periods = backtest_periods
        self.predictor = ShuangseqiuPredictor()
        self.data_dir = "data"
        self.results_dir = "backtest_results"
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 算法列表 (只回测存在的算法)
        self.algorithms = [
            'frequency',      # 基于频率的预测
            'pattern',        # 基于模式的预测
            'hybrid',         # 混合预测
            'correlation'     # 基于相关性的预测
        ]
        
        # 回测结果存储
        self.backtest_results = {}
        
    def calculate_match_count(self, prediction_red, prediction_blue, actual_red, actual_blue):
        """
        计算预测号码与实际开奖号码的匹配数量
        
        Args:
            prediction_red: 预测红球列表
            prediction_blue: 预测蓝球
            actual_red: 实际红球列表
            actual_blue: 实际蓝球
            
        Returns:
            red_matches: 红球命中数量
            blue_match: 蓝球是否命中 (0/1)
        """
        # 红球匹配
        red_matches = len(set(prediction_red) & set(actual_red))
        
        # 蓝球匹配
        blue_match = 1 if prediction_blue == actual_blue else 0
        
        return red_matches, blue_match
    
    def get_test_prediction(self, algorithm_name, test_data):
        """
        获取指定测试数据的预测结果
        
        Args:
            algorithm_name: 算法名称
            test_data: 测试数据 (需要预测的数据)
            
        Returns:
            prediction: 预测结果字典
        """
        # 创建临时预测器，使用排除测试数据的历史数据
        temp_predictor = ShuangseqiuPredictor()
        temp_predictor.data = test_data
        
        # 根据算法名称获取预测
        if algorithm_name == 'frequency':
            predictions = temp_predictor.predict_frequency_based()
        elif algorithm_name == 'pattern':
            predictions = temp_predictor.predict_pattern_based()
        elif algorithm_name == 'hybrid':
            predictions = temp_predictor.predict_hybrid()
        elif algorithm_name == 'ml':
            predictions = temp_predictor.predict_ml_based()
        elif algorithm_name == 'correlation':
            predictions = temp_predictor.predict_correlation_based()
        elif algorithm_name == 'ensemble':
            predictions = temp_predictor.predict_ensemble()
        else:
            raise ValueError(f"未知算法: {algorithm_name}")
        
        # 返回第一个预测结果
        if predictions and len(predictions) > 0:
            return predictions[0]
        else:
            return None
    
    def run_backtest(self):
        """
        运行完整的回测过程
        """
        logger.info("=" * 50)
        logger.info("开始算法回测")
        logger.info(f"回测期数: {self.backtest_periods}")
        logger.info("=" * 50)
        
        # 准备数据
        self.predictor.preprocess_data()
        
        # 检查数据量是否足够
        if len(self.predictor.data) < self.backtest_periods + 10:
            logger.warning(f"数据量不足: {len(self.predictor.data)} 期，需要至少 {self.backtest_periods + 10} 期")
            self.backtest_periods = len(self.predictor.data) - 10
        
        # 回测结果初始化
        algorithm_metrics = {algo: {
            'red_matches': [],
            'blue_matches': [],
            'total_matches': [],
            'win_rates': {}
        } for algo in self.algorithms}
        
        # 期号列表
        periods = range(len(self.predictor.data) - self.backtest_periods, len(self.predictor.data))
        
        logger.info(f"回测范围: 第 {periods[0]} 期 到 第 {periods[-1]} 期")
        
        # 对每期进行回测
        for i, period_idx in enumerate(periods):
            if i % 10 == 0:
                logger.info(f"正在回测第 {i + 1}/{self.backtest_periods} 期...")
            
            # 获取实际开奖结果
            actual_row = self.predictor.data.iloc[period_idx]
            actual_red = [actual_row[f'红球{j}'] for j in range(1, 7)]
            actual_blue = actual_row['蓝球']
            
            # 准备训练数据 (排除当前期)
            train_data = self.predictor.data.iloc[:period_idx]
            
            # 对每种算法进行预测
            for algo_name in self.algorithms:
                try:
                    # 使用训练数据进行预测
                    temp_predictor = ShuangseqiuPredictor()
                    temp_predictor.data = train_data.copy()
                    temp_predictor.preprocess_data()
                    temp_predictor.initialize_prediction_params()
                    
                    # 获取预测结果
                    if algo_name == 'frequency':
                        predictions = temp_predictor.predict_frequency_based()
                    elif algo_name == 'pattern':
                        predictions = temp_predictor.predict_pattern_based()
                    elif algo_name == 'hybrid':
                        predictions = temp_predictor.predict_hybrid()
                    elif algo_name == 'correlation':
                        predictions = temp_predictor.predict_correlation_based()
                    
                    if predictions and len(predictions) > 0:
                        # 分析第一个预测结果
                        prediction = predictions[0]
                        
                        # 支持中英文键名
                        prediction_red = prediction.get('红球', prediction.get('red_balls', []))
                        prediction_blue = prediction.get('蓝球', prediction.get('blue_ball', ''))
                        
                        # 计算匹配数量
                        red_matches, blue_match = self.calculate_match_count(
                            prediction_red, prediction_blue, actual_red, actual_blue
                        )
                        
                        # 存储结果
                        algorithm_metrics[algo_name]['red_matches'].append(red_matches)
                        algorithm_metrics[algo_name]['blue_matches'].append(blue_match)
                        algorithm_metrics[algo_name]['total_matches'].append(red_matches + blue_match)
                        
                except Exception as e:
                    logger.warning(f"算法 {algo_name} 回测第 {period_idx} 期失败: {e}")
                    continue
        
        # 计算回测统计
        results = {}
        for algo_name in self.algorithms:
            metrics = algorithm_metrics[algo_name]
            
            if metrics['red_matches']:
                results[algo_name] = {
                    'avg_red_matches': np.mean(metrics['red_matches']),
                    'avg_blue_matches': np.mean(metrics['blue_matches']),
                    'avg_total_matches': np.mean(metrics['total_matches']),
                    'red_match_distribution': Counter(metrics['red_matches']),
                    'blue_match_rate': np.mean(metrics['blue_matches']),
                    'backtest_count': len(metrics['red_matches']),
                    'win_rates': {}
                }
                
                # 计算各种中奖等级的命中率
                for red_hits in range(7):
                    for blue_hits in [0, 1]:
                        hits_count = 0
                        for red_m, blue_m in zip(metrics['red_matches'], metrics['blue_matches']):
                            if red_m >= red_hits and blue_m == blue_hits:
                                hits_count += 1
                        if len(metrics['red_matches']) > 0:
                            win_rate = hits_count / len(metrics['red_matches']) * 100
                            results[algo_name]['win_rates'][f'{red_hits}+{blue_hits}'] = win_rate
        
        self.backtest_results = results
        
        # 保存回测结果
        self.save_backtest_results()
        
        # 打印回测结果
        self.print_backtest_results()
        
        return results
    
    def save_backtest_results(self):
        """保存回测结果到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存JSON格式
        json_file = os.path.join(self.results_dir, f"backtest_results_{timestamp}.json")
        
        # 转换Counter对象为普通字典
        results_for_json = {}
        for algo_name, metrics in self.backtest_results.items():
            results_for_json[algo_name] = {}
            for key, value in metrics.items():
                if key == 'red_match_distribution':
                    results_for_json[algo_name][key] = dict(value)
                elif key == 'win_rates':
                    results_for_json[algo_name][key] = value
                else:
                    results_for_json[algo_name][key] = float(value) if isinstance(value, (int, np.number)) else value
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results_for_json, f, ensure_ascii=False, indent=2)
        
        logger.info(f"回测结果已保存到: {json_file}")
        
        # 保存为CSV格式（便于分析）
        csv_file = os.path.join(self.results_dir, f"backtest_summary_{timestamp}.csv")
        summary_data = []
        
        for algo_name, metrics in self.backtest_results.items():
            summary_data.append({
                '算法': algo_name,
                '平均红球命中': f"{metrics['avg_red_matches']:.3f}",
                '平均蓝球命中': f"{metrics['avg_blue_matches']:.3f}",
                '平均总命中': f"{metrics['avg_total_matches']:.3f}",
                '蓝球命中率(%)': f"{metrics['blue_match_rate'] * 100:.2f}",
                '回测期数': metrics['backtest_count']
            })
        
        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(csv_file, index=False, encoding='utf-8-sig')
        logger.info(f"回测摘要已保存到: {csv_file}")
    
    def print_backtest_results(self):
        """打印回测结果摘要"""
        logger.info("=" * 50)
        logger.info("回测结果摘要")
        logger.info("=" * 50)
        
        # 按平均总命中排序
        sorted_algorithms = sorted(
            self.backtest_results.items(),
            key=lambda x: x[1]['avg_total_matches'],
            reverse=True
        )
        
        for rank, (algo_name, metrics) in enumerate(sorted_algorithms, 1):
            logger.info(f"\n排名 {rank}: {algo_name} 算法")
            logger.info(f"  平均红球命中: {metrics['avg_red_matches']:.3f}")
            logger.info(f"  平均蓝球命中: {metrics['avg_blue_matches']:.3f}")
            logger.info(f"  平均总命中: {metrics['avg_total_matches']:.3f}")
            logger.info(f"  蓝球命中率: {metrics['blue_match_rate'] * 100:.2f}%")
            logger.info(f"  回测期数: {metrics['backtest_count']}")
            
            # 显示主要中奖命中率
            logger.info(f"  中奖命中率:")
            for key, value in sorted(metrics['win_rates'].items())[:5]:
                logger.info(f"    {key}+: {value:.2f}%")
        
        # 找出最佳算法
        best_algorithm = sorted_algorithms[0][0]
        logger.info("=" * 50)
        logger.info(f"最佳算法: {best_algorithm}")
        logger.info(f"表现: 平均总命中 {sorted_algorithms[0][1]['avg_total_matches']:.3f}")
        logger.info("=" * 50)
        
        # 生成算法权重建议
        self.generate_weight_suggestions()
    
    def generate_weight_suggestions(self):
        """基于回测结果生成算法权重建议"""
        logger.info("\n" + "=" * 50)
        logger.info("算法权重建议")
        logger.info("=" * 50)
        
        # 检查是否有回测结果
        if not self.backtest_results:
            logger.warning("没有回测结果，使用等权重建议")
            equal_weights = {algo: 0.25 for algo in self.algorithms}
            logger.info("建议的算法权重:")
            for algo_name, weight in equal_weights.items():
                logger.info(f"  {algo_name}: {weight * 100:.2f}%")
            return equal_weights
        
        # 基于平均总命中计算权重
        total_hits = sum(metrics['avg_total_matches'] for metrics in self.backtest_results.values())
        
        weights = {}
        for algo_name, metrics in self.backtest_results.items():
            # 基础权重 = 总命中比例
            base_weight = metrics['avg_total_matches'] / total_hits
            
            # 添加蓝球命中率加成 (因为蓝球命中更容易中奖)
            base_weight *= (1 + metrics['blue_match_rate'] * 0.5)
            
            weights[algo_name] = base_weight
        
        # 归一化权重
        total_weight = sum(weights.values())
        normalized_weights = {k: v/total_weight for k, v in weights.items()}
        
        # 按权重排序显示
        sorted_weights = sorted(normalized_weights.items(), key=lambda x: x[1], reverse=True)
        
        logger.info("建议的算法权重:")
        for algo_name, weight in sorted_weights:
            logger.info(f"  {algo_name}: {weight * 100:.2f}%")
        
        # 保存权重建议
        weight_file = os.path.join(self.results_dir, "suggested_weights.json")
        with open(weight_file, 'w', encoding='utf-8') as f:
            json.dump(normalized_weights, f, ensure_ascii=False, indent=2)
        
        logger.info(f"\n权重建议已保存到: {weight_file}")
        logger.info("=" * 50)
        
        return normalized_weights

if __name__ == "__main__":
    import sys
    
    # 获取回测期数参数
    backtest_periods = 100
    if len(sys.argv) > 1:
        try:
            backtest_periods = int(sys.argv[1])
        except ValueError:
            logger.warning("回测期数参数错误，使用默认值100")
    
    logger.info(f"开始算法回测，回测期数: {backtest_periods}")
    
    backtester = AlgorithmBacktester(backtest_periods=backtest_periods)
    results = backtester.run_backtest()
    
    logger.info("算法回测完成!")