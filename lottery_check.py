#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球开奖比对系统
功能：将预测号码与实际开奖结果进行比对，生成中奖报告
"""

import pandas as pd
import os
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("lottery_check.log")
    ]
)
logger = logging.getLogger(__name__)

class LotteryChecker:
    def __init__(self):
        """初始化开奖比对系统"""
        self.data_dir = "data"
        self.prediction_dir = "prediction_results"
        self.smart_dir = "smart_recommendations"
        self.check_dir = "lottery_check_results"
        os.makedirs(self.check_dir, exist_ok=True)
        
        # 加载历史开奖数据
        self.load_lottery_data()
    
    def load_lottery_data(self):
        """加载历史开奖数据"""
        try:
            data_file = os.path.join(self.data_dir, "ssq_history.csv")
            if not os.path.exists(data_file):
                logger.error("历史开奖数据文件不存在")
                self.lottery_data = pd.DataFrame()
                return False
            
            self.lottery_data = pd.read_csv(data_file)
            
            # 确保开奖日期格式正确
            if '开奖日期' in self.lottery_data.columns:
                self.lottery_data['开奖日期'] = pd.to_datetime(self.lottery_data['开奖日期']).dt.strftime('%Y-%m-%d')
            
            logger.info(f"成功加载 {len(self.lottery_data)} 期历史开奖数据")
            return True
        except Exception as e:
            logger.error(f"加载历史开奖数据时出错: {e}")
            return False
    
    def find_matching_lottery(self, prediction_date):
        """
        根据预测日期找到对应的开奖记录
        规则：找到开奖日期 >= 预测日期的第一条记录
        """
        try:
            # 筛选开奖日期 >= 预测日期的记录
            matched = self.lottery_data[self.lottery_data['开奖日期'] >= prediction_date]
            
            if matched.empty:
                return None
            
            # 返回第一条（最近的一次开奖）
            return matched.iloc[0]
        except Exception as e:
            logger.error(f"匹配开奖记录时出错: {e}")
            return None
    
    def calculate_match(self, pred_red, pred_blue, lottery_red, lottery_blue):
        """
        计算命中情况
        pred_red: 预测红球，格式 "01 02 03 04 05 06"
        pred_blue: 预测蓝球，格式 "08"
        lottery_red: 开奖红球列表 [红球1, 红球2, ...]
        lottery_blue: 开奖蓝球
        """
        try:
            # 解析预测号码
            pred_red_set = set(pred_red.split())
            
            # 解析开奖号码（确保格式为两位字符串）
            lottery_red_set = set([str(x).zfill(2) for x in lottery_red])
            lottery_blue_str = str(lottery_blue).zfill(2)
            pred_blue_str = str(pred_blue).strip().zfill(2)
            
            # 计算红球命中数和具体命中的号码
            matched_red_balls = pred_red_set & lottery_red_set
            red_match_count = len(matched_red_balls)
            
            # 将命中的红球排序后转为字符串
            matched_red_str = ' '.join(sorted(matched_red_balls)) if matched_red_balls else '无'
            
            # 计算蓝球命中
            blue_match = (pred_blue_str == lottery_blue_str)
            
            # 判断中奖等级
            prize_level = self.get_prize_level(red_match_count, blue_match)
            
            return {
                '红球命中数': red_match_count,
                '蓝球命中': '是' if blue_match else '否',
                '命中红球': matched_red_str,
                '中奖等级': prize_level
            }
        except Exception as e:
            logger.error(f"计算命中情况时出错: {e}")
            return {
                '红球命中数': 0,
                '蓝球命中': '否',
                '命中红球': '无',
                '中奖等级': '计算错误'
            }
    
    def get_prize_level(self, red_count, blue_match):
        """
        判断中奖等级
        一等奖：6+1
        二等奖：6+0
        三等奖：5+1
        四等奖：5+0 或 4+1
        五等奖：4+0 或 3+1
        六等奖：2+1 或 1+1 或 0+1
        """
        if red_count == 6 and blue_match:
            return '一等奖'
        elif red_count == 6 and not blue_match:
            return '二等奖'
        elif red_count == 5 and blue_match:
            return '三等奖'
        elif red_count == 5 or (red_count == 4 and blue_match):
            return '四等奖'
        elif red_count == 4 or (red_count == 3 and blue_match):
            return '五等奖'
        elif (red_count in [0, 1, 2]) and blue_match:
            return '六等奖'
        else:
            return '未中奖'
    
    def check_prediction_file(self, file_path, method_name, source_type):
        """
        检查单个预测文件
        source_type: 'algorithm' 或 'smart'
        """
        try:
            if not os.path.exists(file_path):
                logger.warning(f"文件不存在: {file_path}")
                return []
            
            df = pd.read_csv(file_path)
            
            if df.empty:
                logger.warning(f"文件为空: {file_path}")
                return []
            
            # 兼容"预测日期"和"推荐日期"两种字段名
            date_field = '预测日期' if '预测日期' in df.columns else '推荐日期'
            if date_field not in df.columns:
                logger.error(f"文件缺少日期字段: {file_path}")
                return []
            
            results = []
            
            # 按预测日期分组
            for prediction_date in df[date_field].unique():
                # 找到对应的开奖记录
                lottery_record = self.find_matching_lottery(prediction_date)
                
                if lottery_record is None:
                    logger.warning(f"预测日期 {prediction_date} 未找到对应的开奖记录（可能还未开奖）")
                    continue
                
                # 获取该预测日期的所有预测
                predictions = df[df[date_field] == prediction_date]
                
                # 提取开奖号码
                lottery_red = [
                    lottery_record['红球1'], lottery_record['红球2'], 
                    lottery_record['红球3'], lottery_record['红球4'],
                    lottery_record['红球5'], lottery_record['红球6']
                ]
                lottery_blue = lottery_record['蓝球']
                lottery_issue = lottery_record['期号']
                lottery_date = lottery_record['开奖日期']
                
                # 比对每一组预测
                for _, pred_row in predictions.iterrows():
                    match_result = self.calculate_match(
                        pred_row['红球'],
                        pred_row['蓝球'],
                        lottery_red,
                        lottery_blue
                    )
                    
                    result = {
                        '预测日期': prediction_date,
                        '预测方法': method_name,
                        '中奖等级': match_result['中奖等级'],
                        '红球命中数': match_result['红球命中数'],
                        '蓝球命中': match_result['蓝球命中'],
                        '命中红球': match_result['命中红球'],
                        '预测红球': pred_row['红球'],
                        '预测蓝球': pred_row['蓝球'],
                        '开奖红球': ' '.join([str(x).zfill(2) for x in lottery_red]),
                        '开奖蓝球': str(lottery_blue).zfill(2),
                        '开奖期号': lottery_issue,
                        '开奖日期': lottery_date
                    }
                    
                    results.append(result)
            
            return results
        except Exception as e:
            logger.error(f"检查预测文件时出错 {file_path}: {e}")
            return []
    
    def check_all_predictions(self):
        """检查所有预测文件"""
        all_results = []
        
        logger.info("=" * 50)
        logger.info("开始检查算法预测结果...")
        logger.info("=" * 50)
        
        # 检查算法预测（prediction_results目录）
        algorithm_methods = [
            '基于频率预测',
            '基于模式预测',
            '混合预测',
            '基于机器学习预测',
            '基于相关性预测',
            '集成预测'
        ]
        
        for method in algorithm_methods:
            file_path = os.path.join(self.prediction_dir, f"{method}_当前.csv")
            logger.info(f"检查: {method}")
            results = self.check_prediction_file(file_path, method, 'algorithm')
            all_results.extend(results)
            if results:
                logger.info(f"  ✓ 找到 {len(results)} 条比对记录")
        
        logger.info("")
        logger.info("=" * 50)
        logger.info("开始检查智能推荐结果...")
        logger.info("=" * 50)
        
        # 检查智能推荐（smart_recommendations目录）
        smart_methods = [
            '号码分散策略',
            '均衡分布策略',
            '个性化推荐'
        ]
        
        for method in smart_methods:
            file_path = os.path.join(self.smart_dir, f"{method}_当前.csv")
            logger.info(f"检查: {method}")
            results = self.check_prediction_file(file_path, method, 'smart')
            all_results.extend(results)
            if results:
                logger.info(f"  ✓ 找到 {len(results)} 条比对记录")
        
        return all_results
    
    def save_results(self, results):
        """保存比对结果"""
        try:
            if not results:
                logger.warning("没有比对结果可保存")
                return False
            
            df = pd.DataFrame(results)
            
            current_date = datetime.now().strftime('%Y-%m-%d')
            current_file = os.path.join(self.check_dir, "开奖比对_当前.csv")
            history_file = os.path.join(self.check_dir, "开奖比对_历史.csv")
            
            # 如果当前文件存在，追加到历史文件
            if os.path.exists(current_file):
                old_df = pd.read_csv(current_file)
                if os.path.exists(history_file):
                    history_df = pd.read_csv(history_file)
                    history_df = pd.concat([history_df, old_df], ignore_index=True)
                else:
                    history_df = old_df
                history_df.to_csv(history_file, index=False, encoding='utf-8-sig')
                logger.info(f"已将上次比对结果追加到历史文件")
            
            # 保存当前比对结果
            df.to_csv(current_file, index=False, encoding='utf-8-sig')
            logger.info(f"比对结果已保存: {current_file}")
            
            # 统计中奖情况
            self.print_statistics(df)
            
            return True
        except Exception as e:
            logger.error(f"保存比对结果时出错: {e}")
            return False
    
    def print_statistics(self, df):
        """打印统计信息"""
        logger.info("")
        logger.info("=" * 50)
        logger.info("中奖统计")
        logger.info("=" * 50)
        
        # 按中奖等级统计
        prize_counts = df['中奖等级'].value_counts()
        
        for prize, count in prize_counts.items():
            logger.info(f"{prize}: {count} 注")
        
        # 按预测方法统计
        logger.info("")
        logger.info("各预测方法中奖情况:")
        method_stats = df.groupby('预测方法')['中奖等级'].apply(
            lambda x: (x != '未中奖').sum()
        )
        
        for method, count in method_stats.items():
            total = len(df[df['预测方法'] == method])
            logger.info(f"{method}: 中奖 {count}/{total} 注")

def main():
    """主函数"""
    logger.info("=" * 50)
    logger.info("双色球开奖比对系统启动")
    logger.info("=" * 50)
    
    checker = LotteryChecker()
    
    # 检查所有预测
    results = checker.check_all_predictions()
    
    if results:
        logger.info("")
        logger.info(f"共找到 {len(results)} 条预测记录进行比对")
        
        # 保存结果
        checker.save_results(results)
        
        logger.info("")
        logger.info("=" * 50)
        logger.info("开奖比对完成！")
        logger.info("=" * 50)
        logger.info(f"结果保存在: lottery_check_results/开奖比对_当前.csv")
    else:
        logger.warning("未找到可比对的预测记录")

if __name__ == "__main__":
    main()
