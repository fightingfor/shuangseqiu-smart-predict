#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据API爬虫 (基于官方API，支持增量更新)
用于从中国福利彩票官方API获取双色球历史开奖数据
支持检查本地历史数据并只抓取新增数据
"""

import requests
import pandas as pd
import json
import os
import time
import random
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("ssq_data_crawler.log")
    ]
)
logger = logging.getLogger(__name__)

class ShuangseqiuAPICrawler:
    def __init__(self):
        """初始化爬虫"""
        self.api_url = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
        
        # 多个User-Agent，随机使用，降低被封风险
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.107 Safari/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.2 Safari/605.1.15',
            'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0'
        ]
        
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 已处理的期号集合，用于去重
        self.processed_qh = set()
        
        # 最新期号，用于增量更新
        self.latest_qh = None
        
        # 加载已有数据
        self.load_existing_data()
    
    def get_headers(self):
        """获取随机User-Agent的请求头"""
        return {
            'Accept': '*/*',
            'Accept-Language': 'zh-CN,zh;q=0.9',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Cookie': f'HMF_CI={self._generate_random_cookie()}',
            'User-Agent': random.choice(self.user_agents),
            'Referer': 'https://www.cwl.gov.cn/kjxx/ssq/kjgg/',
            'Origin': 'https://www.cwl.gov.cn'
        }
    
    def _generate_random_cookie(self):
        """生成随机Cookie值"""
        return ''.join(random.choice('0123456789abcdef') for _ in range(32))
    
    def load_existing_data(self):
        """加载已有数据，避免重复抓取，并确定最新期号"""
        try:
            # 查找最新的数据文件
            data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv') and 'ssq_history' in f]
            if not data_files:
                logger.info("未找到现有数据文件，将进行全量抓取")
                self.existing_data = pd.DataFrame()
                return
            
            # 按修改时间排序，选择最新的文件
            latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(self.data_dir, x)))[-1]
            data_file = os.path.join(self.data_dir, latest_file)
            
            logger.info(f"加载现有数据文件: {data_file}")
            self.existing_data = pd.read_csv(data_file)
            
            # 确保期号列是字符串类型
            if '期号' in self.existing_data.columns:
                self.existing_data['期号'] = self.existing_data['期号'].astype(str)
                self.processed_qh = set(self.existing_data['期号'].tolist())
                
                # 确定最新期号
                try:
                    # 尝试将期号转换为整数，找出最大值
                    qh_int = self.existing_data['期号'].astype(int)
                    self.latest_qh = str(qh_int.max())
                    logger.info(f"已加载 {len(self.processed_qh)} 期历史数据，最新期号: {self.latest_qh}")
                except:
                    # 如果转换失败，则按字符串排序找出最大值
                    self.latest_qh = sorted(self.processed_qh)[-1]
                    logger.info(f"已加载 {len(self.processed_qh)} 期历史数据，最新期号(字符串排序): {self.latest_qh}")
            else:
                logger.warning("现有数据文件格式不正确，缺少期号列，将进行全量抓取")
                self.existing_data = pd.DataFrame()
        except Exception as e:
            logger.error(f"加载现有数据时出错: {e}")
            logger.info("将进行全量抓取")
            self.existing_data = pd.DataFrame()
    
    def fetch_data(self, page_no=1, page_size=30, retry_count=3, retry_delay=5):
        """从API获取数据，使用分页参数"""
        params = {
            'name': 'ssq',
            'pageNo': str(page_no),
            'pageSize': str(page_size),
            'orderBy': 'code',
            'orderType': 'desc',
        }
        
        for attempt in range(retry_count):
            try:
                # 使用随机User-Agent
                headers = self.get_headers()
                
                # 添加随机延迟，模拟人类行为
                sleep_time = random.uniform(1.0, 3.0)
                if attempt > 0:
                    sleep_time = retry_delay + random.uniform(1.0, 3.0)
                time.sleep(sleep_time)
                
                logger.info(f"正在获取第 {page_no} 页数据 (每页 {page_size} 条，尝试 {attempt+1}/{retry_count})...")
                response = requests.get(
                    self.api_url,
                    params=params,
                    headers=headers,
                    timeout=15
                )
                
                if response.status_code != 200:
                    logger.error(f"API请求失败，状态码: {response.status_code}")
                    continue
                
                data = response.json()
                
                if data.get('state') != 0:
                    logger.error(f"API返回错误: {data.get('message')}")
                    continue
                
                if 'result' not in data or not data['result']:
                    logger.error("API返回数据格式错误: 缺少result字段或为空")
                    continue
                
                results = data['result']
                logger.info(f"成功获取到 {len(results)} 条数据")
                return results
            
            except Exception as e:
                logger.error(f"API请求异常: {e}")
                if attempt < retry_count - 1:
                    logger.info(f"等待 {retry_delay} 秒后重试...")
                    time.sleep(retry_delay)
                else:
                    logger.error("已达到最大重试次数，放弃请求")
                    return None
        
        return None
    
    def process_data(self, results):
        """处理API返回的数据"""
        if not results:
            logger.error("没有数据可处理")
            return []
        
        processed_data = []
        new_processed_count = 0
        
        for item in results:
            try:
                code = item.get('code', '')
                if not code:
                    logger.warning("警告: 期号为空，跳过该记录")
                    continue
                
                # 确保期号是字符串类型
                current_qh = str(code)
                
                # 如果这个期号已经处理过，跳过
                if current_qh in self.processed_qh:
                    logger.debug(f"期号 {current_qh} 已处理过，跳过")
                    continue
                
                self.processed_qh.add(current_qh)
                new_processed_count += 1
                
                # 解析日期，格式为 "2025-03-09(日)"
                date_str = item.get('date', '')
                if not date_str:
                    logger.warning("警告: 日期为空，跳过该记录")
                    continue
                
                formatted_date = date_str[:10]  # 取前10个字符，即 "2025-03-09"
                week_day = item.get('week', '')
                
                # 解析红球和蓝球
                red_balls_str = item.get('red', '')
                if not red_balls_str:
                    logger.warning("警告: 红球数据为空，跳过该记录")
                    continue
                
                red_balls = red_balls_str.split(',')
                if len(red_balls) != 6:
                    logger.warning(f"警告: 红球数量不正确 ({len(red_balls)}个)，跳过该记录")
                    continue
                
                blue_str = item.get('blue', '')
                if not blue_str:
                    logger.warning("警告: 蓝球数据为空，跳过该记录")
                    continue
                
                # 构建数据字典
                data_dict = {
                    '期号': current_qh,
                    '开奖日期': formatted_date,
                    '星期': week_day,
                    '红球1': red_balls[0].zfill(2),
                    '红球2': red_balls[1].zfill(2),
                    '红球3': red_balls[2].zfill(2),
                    '红球4': red_balls[3].zfill(2),
                    '红球5': red_balls[4].zfill(2),
                    '红球6': red_balls[5].zfill(2),
                    '蓝球': blue_str.zfill(2),
                }
                
                # 添加其他可能的信息
                if 'sales' in item:
                    data_dict['销售额'] = item['sales']
                if 'poolmoney' in item:
                    data_dict['奖池金额'] = item['poolmoney']
                if 'prizegrades' in item and item['prizegrades']:
                    prize_grades = item['prizegrades']
                    for grade in prize_grades:
                        if grade.get('type') == 1:  # 一等奖
                            data_dict['一等奖注数'] = grade.get('typenum', '')
                            data_dict['一等奖奖金'] = grade.get('typemoney', '')
                        elif grade.get('type') == 2:  # 二等奖
                            data_dict['二等奖注数'] = grade.get('typenum', '')
                            data_dict['二等奖奖金'] = grade.get('typemoney', '')
                        elif grade.get('type') == 3:  # 三等奖
                            data_dict['三等奖注数'] = grade.get('typenum', '')
                            data_dict['三等奖奖金'] = grade.get('typemoney', '')
                
                processed_data.append(data_dict)
                logger.info(f"成功处理期号: {current_qh}, 开奖日期: {formatted_date}")
                
            except Exception as e:
                logger.error(f"处理单条数据时出错: {e}")
                logger.error(f"问题数据: {item}")
                continue
        
        logger.info(f"本次成功处理 {new_processed_count} 条新数据")
        return processed_data
    
    def check_for_new_data(self, max_pages=3):
        """检查是否有新数据，返回是否需要更新"""
        if self.latest_qh is None:
            logger.info("没有本地数据，需要进行全量抓取")
            return True
        
        # 获取第一页数据，检查是否有新期号
        results = self.fetch_data(page_no=1, page_size=30)
        if not results:
            logger.error("无法获取最新数据，无法确定是否需要更新")
            return False
        
        # 检查第一页数据中是否有新期号
        has_new_data = False
        for item in results:
            code = item.get('code', '')
            if not code:
                continue
            
            current_qh = str(code)
            if current_qh not in self.processed_qh:
                logger.info(f"发现新期号: {current_qh}，需要更新数据")
                has_new_data = True
                break
        
        if not has_new_data:
            logger.info("没有发现新数据，无需更新")
        
        return has_new_data
    
    def fetch_and_save_data(self, page_size=30, max_pages=20, incremental=True):
        """批量获取并保存数据，支持增量更新"""
        all_data = []
        
        # 如果有现有数据，先加入
        if not self.existing_data.empty:
            all_data = self.existing_data.to_dict('records')
            logger.info(f"已加载 {len(all_data)} 条现有数据")
            
            # 如果是增量更新模式，先检查是否有新数据
            if incremental:
                if not self.check_for_new_data():
                    logger.info("没有新数据，无需更新")
                    return self.existing_data
        
        # 批量获取数据
        new_data_found = False
        for page in range(1, max_pages + 1):
            logger.info(f"正在获取第 {page}/{max_pages} 页数据...")
            
            # 获取数据
            results = self.fetch_data(page_no=page, page_size=page_size)
            if not results:
                logger.warning(f"第 {page} 页数据获取失败，跳过")
                continue
            
            # 处理数据
            processed_data = self.process_data(results)
            if not processed_data:
                logger.warning(f"第 {page} 页数据处理后为空，跳过")
                continue
            
            # 添加到总数据中
            all_data.extend(processed_data)
            logger.info(f"当前已累计处理 {len(all_data)} 条数据")
            
            # 检查是否有新数据
            if len(processed_data) > 0:
                new_data_found = True
            
            # 如果是增量更新模式，且当前页没有新数据，可以提前结束
            if incremental and len(processed_data) == 0:
                logger.info("当前页没有新数据，增量更新完成")
                break
            
            # 每页之间暂停一下，避免请求过于频繁
            if page < max_pages:
                # 使用较长的随机间隔，降低被封风险
                sleep_time = random.uniform(5.0, 10.0)
                logger.info(f"等待 {sleep_time:.1f} 秒后继续...")
                time.sleep(sleep_time)
        
        # 如果没有找到新数据，直接返回现有数据
        if not new_data_found and not self.existing_data.empty:
            logger.info("没有找到新数据，返回现有数据")
            return self.existing_data
        
        # 转换为DataFrame
        df = pd.DataFrame(all_data)
        
        # 去重并按期号排序
        if not df.empty:
            df = df.drop_duplicates(subset=['期号'])
            
            # 确保期号列是字符串类型，避免排序时的类型错误
            df['期号'] = df['期号'].astype(str)
            
            # 尝试将期号转换为整数进行排序
            try:
                df['期号_排序'] = df['期号'].astype(int)
                df = df.sort_values('期号_排序', ascending=True)
                df = df.drop('期号_排序', axis=1)
            except:
                # 如果转换失败，则按字符串排序
                logger.warning("期号无法转换为整数，使用字符串排序")
                df = df.sort_values('期号', ascending=True)
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"ssq_history_{len(df)}_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        logger.info(f"数据已保存至: {csv_file}")
        logger.info(f"共获取 {len(df)} 条历史数据")
        
        return df
    
    def fetch_all_history_data(self, incremental=True):
        """获取所有历史数据，支持增量更新"""
        if incremental:
            logger.info("开始增量更新双色球历史数据...")
        else:
            logger.info("开始全量获取双色球历史数据...")
        
        # 使用分页参数，每页30条，获取20页，总共最多600条历史数据
        # 使用较小的页大小和较长的间隔，降低被封风险
        return self.fetch_and_save_data(page_size=30, max_pages=20, incremental=incremental)

if __name__ == "__main__":
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='双色球历史数据抓取工具')
    parser.add_argument('--full', action='store_true', help='强制全量抓取，忽略本地数据')
    parser.add_argument('--pages', type=int, default=20, help='最大抓取页数，默认20页')
    args = parser.parse_args()
    
    # 创建爬虫实例
    crawler = ShuangseqiuAPICrawler()
    
    # 创建数据目录
    os.makedirs("data", exist_ok=True)
    
    # 获取历史数据，根据参数决定是否增量更新
    df = crawler.fetch_all_history_data(incremental=not args.full)
    
    logger.info("数据抓取完成")
