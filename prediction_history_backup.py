#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球预测历史管理
用于管理预测结果的留存和比对
"""

import pandas as pd
import os
import json
import logging
from datetime import datetime
import glob

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("prediction_history.log")
    ]
)
logger = logging.getLogger(__name__)

class PredictionHistoryManager:
    def __init__(self):
        """初始化预测历史管理器"""
        self.data_dir = "data"
        self.prediction_dir = "prediction_results"
        self.history_dir = "prediction_history"
        os.makedirs(self.history_dir, exist_ok=True)
        
        self.history_file = os.path.join(self.history_dir, "prediction_history.csv")
        self.comparison_file = os.path.join(self.history_dir, "prediction_comparison.csv")
    
    def save_current_predictions(self):
        """保存当前的预测结果到历史记录"""
        try:
            # 获取当前时间戳
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 查找最新的预测结果文件
            prediction_files = glob.glob(os.path.join(self.prediction_dir, "*.csv"))
            if not prediction_files:
                logger.warning("未找到预测结果文件")
                return False
            
            # 按修改时间排序，获取最新的文件
            latest_files = sorted(prediction_files, key=lambda x: os.path.getmtime(x), reverse=True)
            
            # 读取所有预测方法的结果
            all_predictions = []
            for file_path in latest_files:
                # 检查文件是否是最近生成的（最近10分钟内）
                file_time = os.path.getmtime(file_path)
                current_time = datetime.now().timestamp()
                if current_time - file_time < 600:  # 10分钟内的文件
                    try:
                        df = pd.read_csv(file_path)
                        # 从文件名中提取方法名和时间戳
                        filename = os.path.basename(file_path)
                        if '_' in filename:
                            parts = filename.replace('.csv', '').split('_')
                            if len(parts) >= 3:
                                method_name = '_'.join(parts[:-2])  # 方法名可能包含下划线
                                file_timestamp = '_'.join(parts[-2:])  # 时间戳
                            else:
                                method_name = parts[0]
                                file_timestamp = timestamp
                        else:
                            method_name = filename.replace('.csv', '')
                            file_timestamp = timestamp
                        
                        for _, row in df.iterrows():
                            prediction_record = {
                                '预测时间': file_timestamp,
                                '预测方法': method_name,
                                '预测序号': row['预测序号'],
                                '红球': row['红球'],
                                '蓝球': row['蓝球'],
                                '权重': row.get('权重', 1.0),
                                '开奖期号': '',
                                '开奖红球': '',
                                '开奖蓝球': '',
                                '红球命中数': 0,
                                '蓝球命中': 0,
                                '奖级': '',
                                '已比对': False
                            }
                            all_predictions.append(prediction_record)
                    except Exception as e:
                        logger.error(f"读取预测文件时出错: {e}, 文件: {file_path}")
            
            if not all_predictions:
                logger.warning("未找到有效的预测结果")
                return False
            
            # 转换为DataFrame
            new_df = pd.DataFrame(all_predictions)
            
            # 如果历史文件存在，则追加；否则创建新文件
            if os.path.exists(self.history_file):
                existing_df = pd.read_csv(self.history_file)
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            else:
                combined_df = new_df
            
            # 保存到历史文件
            combined_df.to_csv(self.history_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"成功保存 {len(all_predictions)} 条预测记录到历史文件")
            return True
            
        except Exception as e:
            logger.error(f"保存预测历史时出错: {e}")
            return False
    
    def get_latest_lottery_result(self):
        """获取最新的开奖结果"""
        try:
            # 查找最新的数据文件
            data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv') and 'ssq_history' in f]
            if not data_files:
                logger.error("未找到数据文件")
                return None
            
            # 按修改时间排序，选择最新的文件
            latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(self.data_dir, x)))[-1]
            data_file = os.path.join(self.data_dir, latest_file)
            
            # 读取数据
            df = pd.read_csv(data_file)
            
            # 获取最新一期的开奖结果
            latest_result = df.iloc[-1]
            
            return {
                '期号': str(latest_result['期号']),
                '红球': [str(latest_result[f'红球{i}']).zfill(2) for i in range(1, 7)],
                '蓝球': str(latest_result['蓝球']).zfill(2),
                '开奖日期': latest_result['开奖日期']
            }
            
        except Exception as e:
            logger.error(f"获取最新开奖结果时出错: {e}")
            return None
    
    def compare_predictions_with_result(self, lottery_result):
        """将预测结果与开奖结果进行比对"""
        try:
            if not os.path.exists(self.history_file):
                logger.warning("预测历史文件不存在")
                return False
            
            # 读取预测历史
            df = pd.read_csv(self.history_file)
            
            # 找到未比对的预测记录
            uncompared = df[df['已比对'] == False].copy()
            
            if len(uncompared) == 0:
                logger.info("没有需要比对的预测记录")
                return True
            
            logger.info(f"找到 {len(uncompared)} 条未比对的预测记录")
            
            # 对每条预测记录进行比对
            for idx, row in uncompared.iterrows():
                # 解析预测的红球和蓝球
                pred_red_balls = row['红球'].split()
                pred_blue_ball = row['蓝球']
                
                # 计算红球命中数和具体命中的号码
                red_hits_set = set(pred_red_balls) & set(lottery_result['红球'])
                red_hits = len(red_hits_set)
                red_hits_numbers = sorted(list(red_hits_set))
                
                # 计算蓝球命中
                blue_hit = 1 if pred_blue_ball == lottery_result['蓝球'] else 0
                blue_hits_numbers = [pred_blue_ball] if blue_hit else []
                
                # 判断奖级
                prize_level = self.determine_prize_level(red_hits, blue_hit)
                
                # 更新记录
                df.loc[idx, '开奖期号'] = lottery_result['期号']
                df.loc[idx, '开奖红球'] = ' '.join(lottery_result['红球'])
                df.loc[idx, '开奖蓝球'] = lottery_result['蓝球']
                df.loc[idx, '红球命中数'] = red_hits
                df.loc[idx, '蓝球命中'] = blue_hit
                df.loc[idx, '奖级'] = prize_level
                df.loc[idx, '已比对'] = True
                
                # 添加新的列来记录具体命中的号码
                if '红球命中号码' not in df.columns:
                    df['红球命中号码'] = ''
                if '蓝球命中号码' not in df.columns:
                    df['蓝球命中号码'] = ''
                
                df.loc[idx, '红球命中号码'] = ' '.join(red_hits_numbers) if red_hits_numbers else ''
                df.loc[idx, '蓝球命中号码'] = ' '.join(blue_hits_numbers) if blue_hits_numbers else ''
            
            # 保存更新后的历史文件
            df.to_csv(self.history_file, index=False, encoding='utf-8-sig')
            
            # 生成比对报告
            self.generate_comparison_report(uncompared, lottery_result)
            
            logger.info("预测结果比对完成")
            return True
            
        except Exception as e:
            logger.error(f"比对预测结果时出错: {e}")
            return False
    
    def determine_prize_level(self, red_hits, blue_hit):
        """根据命中情况判断奖级"""
        if red_hits == 6 and blue_hit == 1:
            return "一等奖"
        elif red_hits == 6 and blue_hit == 0:
            return "二等奖"
        elif red_hits == 5 and blue_hit == 1:
            return "三等奖"
        elif (red_hits == 5 and blue_hit == 0) or (red_hits == 4 and blue_hit == 1):
            return "四等奖"
        elif (red_hits == 4 and blue_hit == 0) or (red_hits == 3 and blue_hit == 1):
            return "五等奖"
        elif (red_hits == 2 and blue_hit == 1) or (red_hits == 1 and blue_hit == 1) or (red_hits == 0 and blue_hit == 1):
            return "六等奖"
        else:
            return "未中奖"
    
    def generate_comparison_report(self, compared_predictions, lottery_result):
        """生成比对报告"""
        try:
            # 统计各奖级的命中情况
            prize_stats = {}
            method_stats = {}
            
            for _, row in compared_predictions.iterrows():
                # 重新计算奖级（因为这里的row可能还没有更新）
                pred_red_balls = row['红球'].split()
                pred_blue_ball = row['蓝球']
                red_hits = len(set(pred_red_balls) & set(lottery_result['红球']))
                blue_hit = 1 if pred_blue_ball == lottery_result['蓝球'] else 0
                prize_level = self.determine_prize_level(red_hits, blue_hit)
                
                # 统计奖级
                if prize_level in prize_stats:
                    prize_stats[prize_level] += 1
                else:
                    prize_stats[prize_level] = 1
                
                # 统计预测方法
                method = row['预测方法']
                if method not in method_stats:
                    method_stats[method] = {'total': 0, 'prizes': {}}
                
                method_stats[method]['total'] += 1
                if prize_level in method_stats[method]['prizes']:
                    method_stats[method]['prizes'][prize_level] += 1
                else:
                    method_stats[method]['prizes'][prize_level] = 1
            
            # 生成报告内容
            report_content = f"""# 双色球预测结果比对报告

## 开奖信息
- 期号: {lottery_result['期号']}
- 开奖日期: {lottery_result['开奖日期']}
- 红球: {' '.join(lottery_result['红球'])}
- 蓝球: {lottery_result['蓝球']}

## 预测结果统计
- 总预测数: {len(compared_predictions)}

### 奖级分布
"""
            
            for prize, count in sorted(prize_stats.items()):
                percentage = count / len(compared_predictions) * 100
                report_content += f"- {prize}: {count}注 ({percentage:.2f}%)\n"
            
            report_content += "\n### 各预测方法表现\n"
            
            for method, stats in method_stats.items():
                report_content += f"\n#### {method}\n"
                report_content += f"- 总预测数: {stats['total']}\n"
                for prize, count in sorted(stats['prizes'].items()):
                    percentage = count / stats['total'] * 100
                    report_content += f"- {prize}: {count}注 ({percentage:.2f}%)\n"
            
            # 保存报告
            report_file = os.path.join(self.history_dir, f"comparison_report_{lottery_result['期号']}.md")
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            logger.info(f"比对报告已生成: {report_file}")
            return True
            
        except Exception as e:
            logger.error(f"生成比对报告时出错: {e}")
            return False
    
    def get_prediction_statistics(self):
        """获取预测统计信息"""
        try:
            if not os.path.exists(self.history_file):
                return {}
            
            df = pd.read_csv(self.history_file)
            
            # 总体统计
            total_predictions = len(df)
            compared_predictions = len(df[df['已比对'] == True])
            
            # 奖级统计
            prize_stats = df[df['已比对'] == True]['奖级'].value_counts().to_dict()
            
            # 预测方法统计
            method_stats = {}
            for method in df['预测方法'].unique():
                method_df = df[df['预测方法'] == method]
                compared_method_df = method_df[method_df['已比对'] == True]
                
                method_stats[method] = {
                    'total': len(method_df),
                    'compared': len(compared_method_df),
                    'prizes': compared_method_df['奖级'].value_counts().to_dict() if len(compared_method_df) > 0 else {}
                }
            
            return {
                'total_predictions': total_predictions,
                'compared_predictions': compared_predictions,
                'prize_stats': prize_stats,
                'method_stats': method_stats
            }
            
        except Exception as e:
            logger.error(f"获取预测统计信息时出错: {e}")
            return {}

def main():
    """主函数"""
    manager = PredictionHistoryManager()
    
    # 保存当前预测结果
    logger.info("保存当前预测结果到历史记录...")
    manager.save_current_predictions()
    
    # 获取最新开奖结果
    logger.info("获取最新开奖结果...")
    lottery_result = manager.get_latest_lottery_result()
    
    if lottery_result:
        logger.info(f"最新开奖结果: 期号{lottery_result['期号']}, 红球{lottery_result['红球']}, 蓝球{lottery_result['蓝球']}")
        
        # 比对预测结果
        logger.info("比对预测结果...")
        manager.compare_predictions_with_result(lottery_result)
    else:
        logger.warning("无法获取最新开奖结果，跳过比对")
    
    # 显示统计信息
    stats = manager.get_prediction_statistics()
    if stats:
        logger.info(f"预测统计: 总预测数{stats['total_predictions']}, 已比对{stats['compared_predictions']}")

if __name__ == "__main__":
    main()

