#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据API爬虫
用于从中彩网API获取双色球历史开奖数据
"""

import requests
import json
import pandas as pd
import time
import os
from datetime import datetime

class ShuangseqiuAPICrawler:
    def __init__(self):
        self.api_url = "https://jc.zhcw.com/port/client_json.php"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Referer": "https://www.zhcw.com/kjxx/ssq/",
            "Origin": "https://www.zhcw.com"
        }
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)
    
    def fetch_data(self, params):
        """从API获取数据"""
        try:
            response = requests.post(self.api_url, headers=self.headers, data=params)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"API请求失败，状态码: {response.status_code}")
                return None
        except Exception as e:
            print(f"API请求异常: {e}")
            return None
    
    def fetch_latest_data(self, num_issues=100):
        """获取最近的若干期数据"""
        print(f"开始获取最近 {num_issues} 期双色球数据...")
        
        # 尝试不同的参数组合
        param_combinations = [
            {"lotteryId": "2", "issueCount": str(num_issues), "type": "1", "method": "getLotteryList"},
            {"gameNo": "2", "pageSize": str(num_issues), "pageNo": "1", "type": "1", "method": "getLotteryHistory"},
            {"gameId": "2", "count": str(num_issues), "method": "getHistoryData"}
        ]
        
        data = None
        for params in param_combinations:
            print(f"尝试参数: {params}")
            result = self.fetch_data(params)
            if result and (isinstance(result, dict) and result.get('data') or isinstance(result, list) and len(result) > 0):
                data = result
                print(f"成功获取数据，使用参数: {params}")
                break
            time.sleep(1)  # 避免请求过于频繁
        
        if not data:
            print("所有参数组合均未能获取数据")
            return None
        
        # 解析数据并转换为DataFrame
        df = self.parse_api_data(data)
        if df is None or len(df) == 0:
            print("数据解析失败")
            return None
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"shuangseqiu_api_{len(df)}_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        print(f"数据已保存至: {csv_file}")
        
        return df
    
    def parse_api_data(self, data):
        """解析API返回的数据"""
        try:
            # 尝试不同的数据结构解析
            if isinstance(data, dict) and 'data' in data:
                # 结构1: {"data": [...]}
                items = data['data']
            elif isinstance(data, list):
                # 结构2: [...]
                items = data
            else:
                # 尝试其他可能的结构
                for key in data:
                    if isinstance(data[key], list) and len(data[key]) > 0:
                        items = data[key]
                        break
                else:
                    print("未找到有效的数据结构")
                    return None
            
            # 打印数据结构示例
            print(f"数据结构示例: {json.dumps(items[0], ensure_ascii=False)[:200]}...")
            
            # 根据数据结构提取字段
            data_list = []
            for item in items:
                try:
                    # 尝试不同的字段名称
                    issue_number = item.get('issue') or item.get('issueNo') or item.get('period') or ''
                    draw_date = item.get('date') or item.get('openTime') or item.get('drawTime') or ''
                    
                    # 提取红球和蓝球
                    red_balls = []
                    blue_ball = ''
                    
                    # 尝试不同的号码字段格式
                    if 'red' in item and isinstance(item['red'], list):
                        red_balls = item['red']
                        blue_ball = item.get('blue', [''])[0] if isinstance(item.get('blue'), list) else item.get('blue', '')
                    elif 'redBalls' in item and isinstance(item['redBalls'], list):
                        red_balls = item['redBalls']
                        blue_ball = item.get('blueBall', '')
                    elif 'number' in item:
                        # 可能是"01,02,03,04,05,06+07"格式
                        number_str = item['number']
                        if '+' in number_str:
                            red_part, blue_part = number_str.split('+')
                            red_balls = red_part.split(',')
                            blue_ball = blue_part
                        elif '|' in number_str:
                            red_part, blue_part = number_str.split('|')
                            red_balls = red_part.split(',')
                            blue_ball = blue_part
                    elif 'winNumber' in item:
                        # 可能是"01,02,03,04,05,06,07"格式，最后一个是蓝球
                        number_str = item['winNumber']
                        numbers = number_str.split(',')
                        if len(numbers) >= 7:
                            red_balls = numbers[:6]
                            blue_ball = numbers[6]
                    
                    # 确保红球有6个
                    while len(red_balls) < 6:
                        red_balls.append('')
                    
                    # 提取其他信息
                    sales_amount = item.get('sales') or item.get('totalSales') or item.get('saleAmount') or ''
                    pool_amount = item.get('pool') or item.get('poolAmount') or item.get('prizePool') or ''
                    
                    # 提取奖项信息
                    first_prize_count = ''
                    first_prize_amount = ''
                    second_prize_count = ''
                    second_prize_amount = ''
                    third_prize_count = ''
                    third_prize_amount = ''
                    
                    # 尝试不同的奖项字段格式
                    if 'prizeLevels' in item and isinstance(item['prizeLevels'], list):
                        prize_levels = item['prizeLevels']
                        for level in prize_levels:
                            level_name = level.get('name', '') or level.get('level', '')
                            if '一等奖' in level_name or level_name == '1':
                                first_prize_count = level.get('count', '') or level.get('num', '')
                                first_prize_amount = level.get('amount', '') or level.get('money', '')
                            elif '二等奖' in level_name or level_name == '2':
                                second_prize_count = level.get('count', '') or level.get('num', '')
                                second_prize_amount = level.get('amount', '') or level.get('money', '')
                            elif '三等奖' in level_name or level_name == '3':
                                third_prize_count = level.get('count', '') or level.get('num', '')
                                third_prize_amount = level.get('amount', '') or level.get('money', '')
                    else:
                        # 尝试直接获取奖项字段
                        first_prize_count = item.get('firstPrizeNum', '') or item.get('prizeNum1', '')
                        first_prize_amount = item.get('firstPrizeAmount', '') or item.get('prizeMoney1', '')
                        second_prize_count = item.get('secondPrizeNum', '') or item.get('prizeNum2', '')
                        second_prize_amount = item.get('secondPrizeAmount', '') or item.get('prizeMoney2', '')
                        third_prize_count = item.get('thirdPrizeNum', '') or item.get('prizeNum3', '')
                        third_prize_amount = item.get('thirdPrizeAmount', '') or item.get('prizeMoney3', '')
                    
                    # 构建数据字典
                    data_dict = {
                        '期号': issue_number,
                        '开奖日期': draw_date,
                        '红球1': red_balls[0] if len(red_balls) > 0 else '',
                        '红球2': red_balls[1] if len(red_balls) > 1 else '',
                        '红球3': red_balls[2] if len(red_balls) > 2 else '',
                        '红球4': red_balls[3] if len(red_balls) > 3 else '',
                        '红球5': red_balls[4] if len(red_balls) > 4 else '',
                        '红球6': red_balls[5] if len(red_balls) > 5 else '',
                        '蓝球': blue_ball,
                        '销售额': sales_amount,
                        '一等奖注数': first_prize_count,
                        '一等奖奖金': first_prize_amount,
                        '二等奖注数': second_prize_count,
                        '二等奖奖金': second_prize_amount,
                        '三等奖注数': third_prize_count,
                        '三等奖奖金': third_prize_amount,
                        '奖池金额': pool_amount
                    }
                    
                    data_list.append(data_dict)
                except Exception as e:
                    print(f"解析数据项异常: {e}")
                    continue
            
            # 转换为DataFrame
            df = pd.DataFrame(data_list)
            return df
        
        except Exception as e:
            print(f"解析API数据异常: {e}")
            return None
    
    def fetch_all_data(self):
        """获取所有历史数据"""
        print("开始获取所有双色球历史数据...")
        
        # 尝试不同的参数组合
        param_combinations = [
            {"lotteryId": "2", "issueCount": "5000", "type": "1", "method": "getLotteryList"},
            {"gameNo": "2", "pageSize": "5000", "pageNo": "1", "type": "1", "method": "getLotteryHistory"},
            {"gameId": "2", "count": "5000", "method": "getHistoryData"}
        ]
        
        data = None
        for params in param_combinations:
            print(f"尝试参数: {params}")
            result = self.fetch_data(params)
            if result and (isinstance(result, dict) and result.get('data') or isinstance(result, list) and len(result) > 0):
                data = result
                print(f"成功获取数据，使用参数: {params}")
                break
            time.sleep(1)  # 避免请求过于频繁
        
        if not data:
            print("所有参数组合均未能获取数据")
            return None
        
        # 解析数据并转换为DataFrame
        df = self.parse_api_data(data)
        if df is None or len(df) == 0:
            print("数据解析失败")
            return None
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"shuangseqiu_all_history_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        print(f"数据已保存至: {csv_file}")
        
        return df

if __name__ == "__main__":
    crawler = ShuangseqiuAPICrawler()
    
    # 创建数据目录
    os.makedirs("data", exist_ok=True)
    
    # 尝试获取最近100期数据
    df_latest = crawler.fetch_latest_data(num_issues=100)
    
    # 如果获取最近数据成功，尝试获取所有历史数据
    if df_latest is not None and len(df_latest) > 0:
        print("获取最近数据成功，尝试获取所有历史数据...")
        df_all = crawler.fetch_all_data()
    else:
        print("获取最近数据失败，放弃获取所有历史数据")
