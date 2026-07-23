#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import logging
from datetime import datetime
import glob
from collections import Counter

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PredictionHistoryManager:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, 'data')
        self.history_dir = os.path.join(self.base_dir, 'prediction_history')
        self.history_file = os.path.join(self.history_dir, 'prediction_history.csv')
        
        # 确保目录存在
        os.makedirs(self.history_dir, exist_ok=True)
    
    def save_predictions_to_history(self):
        """保存当前预测结果到历史记录"""
        try:
            # 查找所有预测结果文件（只读取"当前"文件）
            prediction_files = []
            
            # 查找各种预测方法的当前文件
            patterns = [
                '*频率*_当前.csv',
                '*模式*_当前.csv', 
                '*机器学习*_当前.csv',
                '*混合*_当前.csv',
                '*相关性*_当前.csv',
                '*集成*_当前.csv'
            ]
            
            for pattern in patterns:
                files = glob.glob(os.path.join(self.base_dir, 'prediction_results', pattern))
                prediction_files.extend(files)
            
            if not prediction_files:
                logger.warning("未找到预测结果文件")
                return False
            
            all_predictions = []
            
            for file_path in prediction_files:
                try:
                    # 从文件名提取预测方法
                    filename = os.path.basename(file_path)
                    if '频率' in filename:
                        method_name = '频率分析'
                    elif '模式' in filename:
                        method_name = '模式分析'
                    elif '机器学习' in filename:
                        method_name = '机器学习'
                    elif '混合' in filename:
                        method_name = '混合预测'
                    elif '相关性' in filename:
                        method_name = '相关性分析'
                    elif '集成' in filename:
                        method_name = '集成预测'
                    else:
                        method_name = '未知方法'
                    
                    # 读取预测结果
                    df = pd.read_csv(file_path)
                    
                    for _, row in df.iterrows():
                        prediction_record = {
                            '预测日期': row.get('预测日期', datetime.now().strftime('%Y-%m-%d')),
                            '预测方法': method_name,
                            '红球': row['红球'],
                            '蓝球': row['蓝球'],
                            '权重': row.get('权重', 1.0),
                            '开奖期号': '',
                            '开奖红球': '',
                            '开奖蓝球': '',
                            '红球命中数': 0,
                            '蓝球命中': 0,
                            '红球命中号码': '',
                            '蓝球命中号码': '',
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
            
            # Compare each prediction record
            for idx, row in uncompared.iterrows():
                # Safely parse predicted red and blue balls
                red_val = row.get('红球')
                blue_val = row.get('蓝球')
                if pd.isna(red_val) or pd.isna(blue_val):
                    logger.warning(f"Skipping invalid prediction record at index {idx} with empty balls")
                    continue
                
                pred_red_balls = str(red_val).split()
                pred_blue_ball = str(blue_val).strip()
                
                # Calculate red hits
                red_hits_set = set(pred_red_balls) & set(lottery_result['红球'])
                red_hits = len(red_hits_set)
                red_hits_numbers = sorted(list(red_hits_set))
                
                # Calculate blue hits
                blue_hit = 1 if pred_blue_ball == lottery_result['蓝球'] else 0
                blue_hits_numbers = [pred_blue_ball] if blue_hit else []
                
                # Determine prize level
                prize_level = self.determine_prize_level(red_hits, blue_hit)
                
                # Update records
                df.loc[idx, '开奖期号'] = str(lottery_result['期号'])
                df.loc[idx, '开奖红球'] = ' '.join(lottery_result['红球'])
                df.loc[idx, '开奖蓝球'] = str(lottery_result['蓝球'])
                df.loc[idx, '蓝球命中号码'] = ' '.join(blue_hits_numbers) if blue_hits_numbers else ''
                df.loc[idx, '已比对'] = True
            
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
        """生成详细的比对报告"""
        try:
            # 统计各奖级的命中情况
            prize_stats = {}
            method_stats = {}
            detailed_results = []
            
            for _, row in compared_predictions.iterrows():
                # Re-calculate detailed hit info safely
                red_val = row.get('红球')
                blue_val = row.get('蓝球')
                if pd.isna(red_val) or pd.isna(blue_val):
                    continue
                
                pred_red_balls = str(red_val).split()
                pred_blue_ball = str(blue_val).strip()
                
                # 计算红球命中数和具体命中的号码
                red_hits_set = set(pred_red_balls) & set(lottery_result['红球'])
                red_hits = len(red_hits_set)
                red_hits_numbers = sorted(list(red_hits_set))
                
                # 计算蓝球命中
                blue_hit = 1 if pred_blue_ball == lottery_result['蓝球'] else 0
                blue_hits_numbers = [pred_blue_ball] if blue_hit else []
                
                prize_level = self.determine_prize_level(red_hits, blue_hit)
                
                # 记录详细结果
                detailed_result = {
                    'method': row['预测方法'],
                    'predicted_red': pred_red_balls,
                    'predicted_blue': pred_blue_ball,
                    'red_hits_count': red_hits,
                    'red_hits_numbers': red_hits_numbers,
                    'blue_hit': blue_hit,
                    'blue_hits_numbers': blue_hits_numbers,
                    'prize_level': prize_level,
                    'weight': row.get('权重', 1.0)
                }
                detailed_results.append(detailed_result)
                
                # 统计奖级
                if prize_level in prize_stats:
                    prize_stats[prize_level] += 1
                else:
                    prize_stats[prize_level] = 1
                
                # 统计预测方法
                method = row['预测方法']
                if method not in method_stats:
                    method_stats[method] = {'total': 0, 'prizes': {}, 'details': []}
                
                method_stats[method]['total'] += 1
                method_stats[method]['details'].append(detailed_result)
                if prize_level in method_stats[method]['prizes']:
                    method_stats[method]['prizes'][prize_level] += 1
                else:
                    method_stats[method]['prizes'][prize_level] = 1
            
            # 生成报告内容
            report_content = f"""# 双色球预测结果比对报告

## 开奖信息
- **期号**: {lottery_result['期号']}
- **开奖日期**: {lottery_result['开奖日期']}
- **开奖红球**: {' '.join(lottery_result['红球'])}
- **开奖蓝球**: {lottery_result['蓝球']}

## 预测结果统计
- **总预测数**: {len(compared_predictions)}

### 奖级分布
"""
            
            # 按奖级重要性排序
            prize_order = ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "未中奖"]
            for prize in prize_order:
                if prize in prize_stats:
                    count = prize_stats[prize]
                    percentage = count / len(compared_predictions) * 100
                    report_content += f"- **{prize}**: {count}注 ({percentage:.2f}%)\n"
            
            report_content += "\n## 各预测方法详细表现\n"
            
            for method, stats in method_stats.items():
                report_content += f"\n### {method}\n"
                report_content += f"- **总预测数**: {stats['total']}\n\n"
                
                # 奖级统计
                report_content += "#### 奖级分布\n"
                for prize in prize_order:
                    if prize in stats['prizes']:
                        count = stats['prizes'][prize]
                        percentage = count / stats['total'] * 100
                        report_content += f"- **{prize}**: {count}注 ({percentage:.2f}%)\n"
                
                # 详细预测结果
                report_content += "\n#### 详细预测结果\n"
                report_content += "| 序号 | 预测红球 | 预测蓝球 | 红球命中数 | 红球命中号码 | 蓝球命中 | 蓝球命中号码 | 奖级 | 权重 |\n"
                report_content += "|------|----------|----------|------------|--------------|----------|--------------|------|------|\n"
                
                for i, detail in enumerate(stats['details'], 1):
                    red_pred = ' '.join(detail['predicted_red'])
                    red_hits_str = ' '.join(detail['red_hits_numbers']) if detail['red_hits_numbers'] else '无'
                    blue_hits_str = ' '.join(detail['blue_hits_numbers']) if detail['blue_hits_numbers'] else '无'
                    blue_hit_status = '是' if detail['blue_hit'] else '否'
                    
                    report_content += f"| {i} | {red_pred} | {detail['predicted_blue']} | {detail['red_hits_count']} | {red_hits_str} | {blue_hit_status} | {blue_hits_str} | {detail['prize_level']} | {detail['weight']:.2f} |\n"
            
            # 添加总结分析
            report_content += "\n## 总结分析\n"
            
            # 计算总体命中率
            total_with_prize = sum(count for prize, count in prize_stats.items() if prize != "未中奖")
            hit_rate = total_with_prize / len(compared_predictions) * 100 if len(compared_predictions) > 0 else 0
            
            report_content += f"- **总体中奖率**: {hit_rate:.2f}% ({total_with_prize}/{len(compared_predictions)})\n"
            
            # 最佳预测方法
            best_method = None
            best_hit_rate = 0
            for method, stats in method_stats.items():
                method_with_prize = sum(count for prize, count in stats['prizes'].items() if prize != "未中奖")
                method_hit_rate = method_with_prize / stats['total'] * 100 if stats['total'] > 0 else 0
                if method_hit_rate > best_hit_rate:
                    best_hit_rate = method_hit_rate
                    best_method = method
            
            if best_method:
                report_content += f"- **最佳预测方法**: {best_method} (中奖率: {best_hit_rate:.2f}%)\n"
            
            # 红球命中分析
            all_red_hits = []
            for detail in detailed_results:
                all_red_hits.extend(detail['red_hits_numbers'])
            
            if all_red_hits:
                red_hit_counter = Counter(all_red_hits)
                most_hit_red = red_hit_counter.most_common(3)
                report_content += f"- **红球命中频次最高**: {', '.join([f'{num}({count}次)' for num, count in most_hit_red])}\n"
            
            # 蓝球命中分析
            blue_hit_count = sum(1 for detail in detailed_results if detail['blue_hit'])
            blue_hit_rate = blue_hit_count / len(detailed_results) * 100 if detailed_results else 0
            report_content += f"- **蓝球命中率**: {blue_hit_rate:.2f}% ({blue_hit_count}/{len(detailed_results)})\n"
            
            # 保存报告
            report_file = os.path.join(self.history_dir, f"comparison_report_{lottery_result['期号']}.md")
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            logger.info(f"详细比对报告已生成: {report_file}")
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
    if manager.save_predictions_to_history():
        logger.info("预测结果保存成功")
    else:
        logger.error("预测结果保存失败")
        return
    
    # 获取最新开奖结果
    logger.info("获取最新开奖结果...")
    lottery_result = manager.get_latest_lottery_result()
    
    if lottery_result:
        logger.info(f"获取到最新开奖结果: {lottery_result['期号']} 期")
        
        # 比对预测结果
        logger.info("开始比对预测结果...")
        if manager.compare_predictions_with_result(lottery_result):
            logger.info("预测结果比对完成")
            
            # 显示统计信息
            stats = manager.get_prediction_statistics()
            if stats:
                logger.info(f"预测统计: 总计 {stats['total_predictions']} 条，已比对 {stats['compared_predictions']} 条")
        else:
            logger.error("预测结果比对失败")
    else:
        logger.error("无法获取最新开奖结果")

if __name__ == "__main__":
    main()

