#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球智能推荐系统
提供个性化号码推荐，而非预测
核心功能：
1. 避开热门号码组合（减少分奖风险）
2. 个性化推荐（支持幸运数字）
3. 号码分散策略（降低撞号概率）
4. 成本控制（合理投注）
"""

import pandas as pd
import numpy as np
import os
import logging
import random
from datetime import datetime
from collections import Counter
from itertools import combinations

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("smart_recommendation.log")
    ]
)
logger = logging.getLogger(__name__)

class SmartRecommendation:
    def __init__(self):
        """初始化智能推荐系统"""
        self.data_dir = "data"
        self.analysis_dir = "analysis_results"
        self.recommendation_dir = "smart_recommendations"
        os.makedirs(self.recommendation_dir, exist_ok=True)
        
        # 加载历史数据
        self.load_data()
        
        # 分析热门号码
        self.analyze_popular_numbers()
        
    def load_data(self):
        """加载历史数据"""
        try:
            data_file = os.path.join(self.data_dir, "ssq_history.csv")
            if not os.path.exists(data_file):
                logger.error("历史数据文件不存在")
                self.data = pd.DataFrame()
                return False
            
            self.data = pd.read_csv(data_file)
            logger.info(f"成功加载 {len(self.data)} 期历史数据")
            
            # 预处理数据
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.data.columns:
                    self.data[col] = self.data[col].astype(str).str.zfill(2)
            
            if '蓝球' in self.data.columns:
                self.data['蓝球'] = self.data['蓝球'].astype(str).str.zfill(2)
            
            return True
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            return False
    
    def analyze_popular_numbers(self):
        """分析热门号码组合"""
        try:
            # 统计红球频率
            red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in self.data.columns:
                    red_balls.extend(self.data[col].tolist())
            
            self.red_frequency = Counter(red_balls)
            
            # 统计蓝球频率
            if '蓝球' in self.data.columns:
                self.blue_frequency = Counter(self.data['蓝球'].tolist())
            
            # 统计最近30期的热门号码
            recent_data = self.data.tail(30)
            recent_red_balls = []
            for i in range(1, 7):
                col = f'红球{i}'
                if col in recent_data.columns:
                    recent_red_balls.extend(recent_data[col].tolist())
            
            self.recent_hot_numbers = set([ball for ball, count in Counter(recent_red_balls).most_common(10)])
            
            # 统计常见组合（2球组合）
            self.common_pairs = Counter()
            for _, row in self.data.iterrows():
                red_balls_in_row = [row[f'红球{i}'] for i in range(1, 7) if f'红球{i}' in row]
                for pair in combinations(red_balls_in_row, 2):
                    self.common_pairs[tuple(sorted(pair))] += 1
            
            logger.info("热门号码分析完成")
            return True
        except Exception as e:
            logger.error(f"分析热门号码时出错: {e}")
            return False
    
    def recommend_diverse(self, num_sets=5):
        """
        推荐策略1：号码分散策略
        避开热门号码，生成独特组合
        """
        try:
            recommendations = []
            
            # 获取冷号（出现频率较低的号码）
            sorted_red = sorted(self.red_frequency.items(), key=lambda x: x[1])
            cold_numbers = [ball for ball, count in sorted_red[:20]]  # 最冷的20个号码
            
            for _ in range(num_sets):
                # 从冷号中随机选择，同时保证一定的分散性
                red_balls = []
                
                # 确保号码跨度大
                zones = {
                    'small': [str(i).zfill(2) for i in range(1, 12)],
                    'middle': [str(i).zfill(2) for i in range(12, 23)],
                    'large': [str(i).zfill(2) for i in range(23, 34)]
                }
                
                # 每个区域至少选1个
                for zone_name, zone_numbers in zones.items():
                    available = [n for n in zone_numbers if n in cold_numbers or n not in self.recent_hot_numbers]
                    if available:
                        selected = random.choice(available)
                        red_balls.append(selected)
                
                # 补充到6个
                while len(red_balls) < 6:
                    candidate = random.choice(cold_numbers)
                    if candidate not in red_balls:
                        red_balls.append(candidate)
                
                # 避开常见的号码对
                pair_penalty = 0
                for pair in combinations(red_balls, 2):
                    if tuple(sorted(pair)) in self.common_pairs:
                        pair_penalty += self.common_pairs[tuple(sorted(pair))]
                
                # 选择蓝球（避开热门）
                sorted_blue = sorted(self.blue_frequency.items(), key=lambda x: x[1])
                blue_ball = random.choice([ball for ball, count in sorted_blue[:10]])
                
                red_balls.sort(key=lambda x: int(x))
                
                recommendations.append({
                    '推荐序号': len(recommendations) + 1,
                    '红球': ' '.join(red_balls),
                    '蓝球': blue_ball
                })
            
            return recommendations
        except Exception as e:
            logger.error(f"号码分散推荐时出错: {e}")
            return []
    
    def recommend_balanced(self, num_sets=5):
        """
        推荐策略2：均衡策略
        考虑奇偶、大小、和值的均衡分布
        """
        try:
            recommendations = []
            
            for _ in range(num_sets):
                red_balls = []
                
                # 奇偶比例：3:3 或 4:2
                odd_count = random.choice([3, 4])
                even_count = 6 - odd_count
                
                # 大小比例：大号(18-33) vs 小号(1-17)
                large_count = random.choice([2, 3, 4])
                small_count = 6 - large_count
                
                # 选择奇数
                odd_numbers = [str(i).zfill(2) for i in range(1, 34) if i % 2 == 1]
                selected_odds = random.sample(odd_numbers, odd_count)
                red_balls.extend(selected_odds)
                
                # 选择偶数
                even_numbers = [str(i).zfill(2) for i in range(1, 34) if i % 2 == 0]
                available_evens = [n for n in even_numbers if n not in red_balls]
                selected_evens = random.sample(available_evens, even_count)
                red_balls.extend(selected_evens)
                
                # 检查大小号比例，如果不符合则调整
                current_large = sum(1 for ball in red_balls if int(ball) >= 18)
                if current_large != large_count:
                    # 需要调整
                    pass  # 简化处理，保持当前组合
                
                # 计算和值，确保在合理范围（70-140）
                sum_value = sum(int(ball) for ball in red_balls)
                attempts = 0
                while (sum_value < 70 or sum_value > 140) and attempts < 10:
                    # 替换一个球
                    if sum_value < 70:
                        # 替换最小的球为较大的球
                        min_ball = min(red_balls, key=lambda x: int(x))
                        red_balls.remove(min_ball)
                        new_ball = str(random.randint(20, 33)).zfill(2)
                        while new_ball in red_balls:
                            new_ball = str(random.randint(20, 33)).zfill(2)
                        red_balls.append(new_ball)
                    else:
                        # 替换最大的球为较小的球
                        max_ball = max(red_balls, key=lambda x: int(x))
                        red_balls.remove(max_ball)
                        new_ball = str(random.randint(1, 13)).zfill(2)
                        while new_ball in red_balls:
                            new_ball = str(random.randint(1, 13)).zfill(2)
                        red_balls.append(new_ball)
                    
                    sum_value = sum(int(ball) for ball in red_balls)
                    attempts += 1
                
                # 选择蓝球（奇偶随机）
                blue_ball = str(random.randint(1, 16)).zfill(2)
                
                red_balls.sort(key=lambda x: int(x))
                
                recommendations.append({
                    '推荐序号': len(recommendations) + 1,
                    '红球': ' '.join(red_balls),
                    '蓝球': blue_ball
                })
            
            return recommendations
        except Exception as e:
            logger.error(f"均衡策略推荐时出错: {e}")
            return []
    
    def recommend_custom(self, lucky_red_numbers=None, lucky_blue_numbers=None, exclude_numbers=None, num_sets=5):
        """
        推荐策略3：个性化推荐
        支持用户指定红球和蓝球的幸运数字，以及排除数字
        蓝球支持多个，每组随机选择一个
        """
        try:
            recommendations = []
            
            # 处理红球幸运数字
            if lucky_red_numbers is None:
                lucky_red_numbers = []
            else:
                lucky_red_numbers = [str(n).zfill(2) for n in lucky_red_numbers if 1 <= n <= 33]
            
            # 处理蓝球幸运数字（支持多个）
            if lucky_blue_numbers is None or len(lucky_blue_numbers) == 0:
                lucky_blues = []  # 空列表表示没有幸运蓝球
            else:
                lucky_blues = [str(n).zfill(2) for n in lucky_blue_numbers if 1 <= n <= 16]
            
            # 处理排除数字
            if exclude_numbers is None:
                exclude_numbers = []
            else:
                exclude_numbers = [str(n).zfill(2) for n in exclude_numbers if 1 <= n <= 33]
            
            for _ in range(num_sets):
                red_balls = []
                
                # 首先加入红球幸运数字
                red_balls.extend(lucky_red_numbers[:6])  # 最多6个
                
                # 补充剩余红球号码
                available = [str(i).zfill(2) for i in range(1, 34) 
                           if str(i).zfill(2) not in red_balls 
                           and str(i).zfill(2) not in exclude_numbers]
                
                needed = 6 - len(red_balls)
                if needed > 0:
                    selected = random.sample(available, min(needed, len(available)))
                    red_balls.extend(selected)
                
                # 如果还不够6个，随机补充
                while len(red_balls) < 6:
                    ball = str(random.randint(1, 33)).zfill(2)
                    if ball not in red_balls:
                        red_balls.append(ball)
                
                # 选择蓝球：如果有幸运蓝球列表，随机选一个；否则随机生成
                if lucky_blues and len(lucky_blues) > 0:
                    blue_ball = random.choice(lucky_blues)  # 从幸运蓝球中随机选一个
                else:
                    blue_ball = str(random.randint(1, 16)).zfill(2)
                
                red_balls.sort(key=lambda x: int(x))
                
                recommendations.append({
                    '推荐序号': len(recommendations) + 1,
                    '红球': ' '.join(red_balls),
                    '蓝球': blue_ball
                })
            
            return recommendations
        except Exception as e:
            logger.error(f"个性化推荐时出错: {e}")
            return []
    
    def recommend_cost_effective(self, budget=20, num_sets=None):
        """
        推荐策略4：成本控制策略
        根据预算生成合理的投注组合
        """
        try:
            # 每注2元，计算能买多少注
            if num_sets is None:
                num_sets = min(budget // 2, 10)  # 最多推荐10组
            
            recommendations = []
            
            # 使用简单随机策略，确保号码不重复
            generated_sets = set()
            
            while len(recommendations) < num_sets:
                # 随机生成号码
                red_balls = random.sample([str(i).zfill(2) for i in range(1, 34)], 6)
                blue_ball = str(random.randint(1, 16)).zfill(2)
                
                red_balls.sort(key=lambda x: int(x))
                combo = ' '.join(red_balls) + ' | ' + blue_ball
                
                # 确保不重复
                if combo not in generated_sets:
                    generated_sets.add(combo)
                    
                    recommendations.append({
                        '推荐序号': len(recommendations) + 1,
                        '红球': ' '.join(red_balls),
                        '蓝球': blue_ball,
                        '策略': '成本控制',
                        '单注成本': 2,
                        '说明': f'预算{budget}元内推荐'
                    })
            
            total_cost = len(recommendations) * 2
            logger.info(f"成本控制推荐: 推荐{len(recommendations)}注，总成本{total_cost}元")
            
            return recommendations
        except Exception as e:
            logger.error(f"成本控制推荐时出错: {e}")
            return []
    
    def generate_all_recommendations(self, lucky_red_numbers=None, lucky_blue_numbers=None, exclude_numbers=None, num_sets=3):
        """生成所有推荐策略的结果"""
        try:
            logger.info("开始生成智能推荐...")
            
            all_recommendations = {}
            
            # 策略1：号码分散
            logger.info("生成号码分散推荐...")
            all_recommendations['号码分散策略'] = self.recommend_diverse(num_sets=num_sets)
            
            # 策略2：均衡分布
            logger.info("生成均衡分布推荐...")
            all_recommendations['均衡分布策略'] = self.recommend_balanced(num_sets=num_sets)
            
            # 策略3：个性化
            logger.info("生成个性化推荐...")
            all_recommendations['个性化推荐'] = self.recommend_custom(
                lucky_red_numbers=lucky_red_numbers,
                lucky_blue_numbers=lucky_blue_numbers,
                exclude_numbers=exclude_numbers,
                num_sets=num_sets
            )
            
            # 删除成本控制策略
            
            # 保存推荐结果
            self.save_recommendations(all_recommendations)
            
            logger.info("智能推荐生成完成")
            return all_recommendations
        except Exception as e:
            logger.error(f"生成推荐时出错: {e}")
            return {}
    
    def save_recommendations(self, all_recommendations):
        """保存推荐结果到文件"""
        try:
            current_date = datetime.now().strftime('%Y-%m-%d')
            
            # 保存每种策略到单独的CSV文件
            for strategy_name, recommendations in all_recommendations.items():
                if recommendations:
                    # 为每个推荐添加预测日期
                    for rec in recommendations:
                        rec['预测日期'] = current_date
                    
                    # 调整字段顺序，预测日期放在最前面
                    df = pd.DataFrame(recommendations)
                    cols = ['预测日期', '推荐序号', '红球', '蓝球']
                    df = df[cols]
                    # 调整字段顺序，推荐日期放在最前面
                    df = pd.DataFrame(recommendations)
                    cols = ['推荐日期', '推荐序号', '红球', '蓝球']
                    df = df[cols]
                    
                    # 当前推荐文件
                    current_file = os.path.join(self.recommendation_dir, f"{strategy_name}_当前.csv")
                    history_file = os.path.join(self.recommendation_dir, f"{strategy_name}_历史.csv")
                    
                    # 如果当前文件存在，追加到历史文件
                    if os.path.exists(current_file):
                        old_df = pd.read_csv(current_file)
                        if os.path.exists(history_file):
                            history_df = pd.read_csv(history_file)
                            history_df = pd.concat([history_df, old_df], ignore_index=True)
                        else:
                            history_df = old_df
                        history_df.to_csv(history_file, index=False, encoding='utf-8-sig')
                        logger.info(f"已将上次推荐追加到历史文件: {history_file}")
                    
                    # 保存当前推荐
                    df.to_csv(current_file, index=False, encoding='utf-8-sig')
                    logger.info(f"推荐结果已保存: {current_file}")
            
            logger.info("所有推荐结果保存完成")
            return True
        except Exception as e:
            logger.error(f"保存推荐结果时出错: {e}")
            return False

def load_config():
    """加载配置文件"""
    config = {
        'lucky_red_numbers': [],
        'lucky_blue_numbers': [],  # 改为列表，支持多个
        'exclude_numbers': [],
        'budget': 10,
        'num_sets': 3
    }
    
    try:
        config_file = 'smart_config.conf'
        if os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        if key == 'LUCKY_RED_NUMBERS' and value:
                            config['lucky_red_numbers'] = [int(x.strip()) for x in value.split(',') if x.strip()]
                        elif key == 'LUCKY_BLUE_NUMBERS' and value:  # 支持多个蓝球
                            config['lucky_blue_numbers'] = [int(x.strip()) for x in value.split(',') if x.strip()]
                        elif key == 'EXCLUDE_NUMBERS' and value:
                            config['exclude_numbers'] = [int(x.strip()) for x in value.split(',') if x.strip()]
                        elif key == 'BUDGET' and value:
                            config['budget'] = int(value)
                        elif key == 'NUM_SETS_PER_STRATEGY' and value:
                            config['num_sets'] = int(value)
            
            logger.info(f"配置加载成功: 红球幸运数字={config['lucky_red_numbers']}, 蓝球幸运数字={config['lucky_blue_numbers']}, 预算={config['budget']}元")
        else:
            logger.warning("配置文件不存在，使用默认配置")
    except Exception as e:
        logger.error(f"加载配置文件时出错: {e}，使用默认配置")
    
    return config

def main():
    """主函数"""
    logger.info("=" * 50)
    logger.info("双色球智能推荐系统启动")
    logger.info("=" * 50)
    
    # 加载配置
    config = load_config()
    
    # 创建推荐系统
    recommender = SmartRecommendation()
    
    # 使用配置文件中的参数
    lucky_red_numbers = config['lucky_red_numbers']
    lucky_blue_numbers = config['lucky_blue_numbers']  # 支持多个
    exclude_numbers = config['exclude_numbers']
    num_sets = config['num_sets']
    
    logger.info(f"使用配置: 红球幸运数字={lucky_red_numbers}, 蓝球幸运数字={lucky_blue_numbers}, 排除数字={exclude_numbers}")
    
    # 生成推荐
    recommendations = recommender.generate_all_recommendations(
        lucky_red_numbers=lucky_red_numbers,
        lucky_blue_numbers=lucky_blue_numbers,
        exclude_numbers=exclude_numbers,
        num_sets=num_sets
    )
    
    # 打印推荐摘要
    print("\n" + "=" * 50)
    print("智能推荐生成完成！")
    print("=" * 50)
    for strategy_name, recs in recommendations.items():
        print(f"\n【{strategy_name}】推荐了 {len(recs)} 组号码")
        if recs:
            print(f"示例：{recs[0]['红球']} + {recs[0]['蓝球']}")
    
    print("\n推荐结果已保存到 smart_recommendations/ 目录")
    print("=" * 50)

if __name__ == "__main__":
    main()
