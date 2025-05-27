#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据爬虫
用于抓取中彩网双色球历史开奖数据
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import os
import re
from datetime import datetime

class ShuangseqiuCrawler:
    def __init__(self):
        self.base_url = "https://www.zhcw.com/kjxx/ssq/"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)
        
    def get_page_content(self, url):
        """获取页面内容"""
        try:
            response = requests.get(url, headers=self.headers)
            response.encoding = 'utf-8'
            if response.status_code == 200:
                return response.text
            else:
                print(f"请求失败，状态码: {response.status_code}")
                return None
        except Exception as e:
            print(f"请求异常: {e}")
            return None
    
    def parse_history_data(self, html_content):
        """解析历史数据页面"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # 查找所有可能包含数据的行
        data_rows = soup.find_all('tr')
        
        # 过滤出包含期号和日期的行（数据行）
        data_rows = [row for row in data_rows if row.find('td') and 
                    re.search(r'\d{7}', row.text) and 
                    re.search(r'\d{4}-\d{2}-\d{2}', row.text)]
        
        if not data_rows:
            print("未找到数据行")
            return []
        
        data_list = []
        
        for row in data_rows:
            try:
                cells = row.find_all('td')
                if len(cells) < 8:  # 确保有足够的单元格
                    continue
                
                # 提取期号
                issue_number = cells[0].text.strip()
                
                # 提取开奖日期
                draw_date = cells[1].text.strip()
                
                # 提取红球号码
                red_balls = []
                red_ball_spans = cells[2].find_all('span', class_='red_ball')
                for span in red_ball_spans:
                    red_balls.append(span.text.strip())
                
                # 提取蓝球号码
                blue_ball = cells[3].find('span', class_='blue_ball').text.strip()
                
                # 提取销售额
                sales_amount = cells[4].text.strip().replace(',', '')
                
                # 提取一等奖信息
                first_prize_count = cells[5].text.strip()
                first_prize_amount = ''
                if len(cells) > 6:
                    first_prize_amount = cells[6].text.strip().replace(',', '')
                
                # 提取二等奖信息
                second_prize_count = ''
                second_prize_amount = ''
                if len(cells) > 8:
                    second_prize_count = cells[7].text.strip()
                    second_prize_amount = cells[8].text.strip().replace(',', '')
                
                # 提取三等奖信息
                third_prize_count = ''
                third_prize_amount = ''
                if len(cells) > 10:
                    third_prize_count = cells[9].text.strip()
                    third_prize_amount = cells[10].text.strip().replace(',', '')
                
                # 提取奖池金额
                pool_amount = ''
                if len(cells) > 11:
                    pool_amount = cells[11].text.strip().replace(',', '')
                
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
                print(f"解析行数据异常: {e}")
                continue
        
        return data_list
    
    def get_total_pages(self, html_content):
        """获取总页数"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # 查找分页信息
        pagination = soup.find('div', class_='page')
        if not pagination:
            # 尝试其他可能的分页元素
            pagination = soup.find('div', class_='fenye')
            if not pagination:
                print("未找到分页信息，默认为1页")
                return 1
        
        # 查找最后一页的链接
        page_links = pagination.find_all('a')
        if not page_links:
            return 1
        
        # 尝试从所有页码链接中找到最大值
        max_page = 1
        for link in page_links:
            page_text = link.text.strip()
            if page_text.isdigit():
                page_num = int(page_text)
                if page_num > max_page:
                    max_page = page_num
            
            # 如果无法直接获取，尝试从URL中提取
            href = link.get('href', '')
            page_match = re.search(r'page=(\d+)', href)
            if page_match:
                page_num = int(page_match.group(1))
                if page_num > max_page:
                    max_page = page_num
        
        return max_page
    
    def crawl_all_data(self):
        """抓取所有历史数据"""
        print("开始抓取双色球历史数据...")
        
        # 获取首页内容
        first_page_content = self.get_page_content(self.base_url)
        if not first_page_content:
            print("获取首页失败")
            return None
        
        # 解析首页数据
        data_list = self.parse_history_data(first_page_content)
        
        # 获取总页数
        total_pages = self.get_total_pages(first_page_content)
        print(f"总页数: {total_pages}")
        
        # 抓取剩余页面数据
        for page in range(2, total_pages + 1):
            print(f"正在抓取第 {page}/{total_pages} 页...")
            page_url = f"{self.base_url}?page={page}"
            page_content = self.get_page_content(page_url)
            
            if page_content:
                page_data = self.parse_history_data(page_content)
                data_list.extend(page_data)
            
            # 添加延时，避免请求过于频繁
            time.sleep(1)
        
        print(f"数据抓取完成，共获取 {len(data_list)} 条记录")
        
        # 转换为DataFrame
        df = pd.DataFrame(data_list)
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"shuangseqiu_history_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        print(f"数据已保存至: {csv_file}")
        
        return df
    
    def crawl_latest_data(self, num_issues=100):
        """抓取最近的若干期数据"""
        print(f"开始抓取最近 {num_issues} 期双色球数据...")
        
        # 构建URL，尝试不同的参数格式
        urls = [
            f"{self.base_url}?pageNum={num_issues}",
            f"{self.base_url}?page=1&pageSize={num_issues}",
            f"{self.base_url}?limit={num_issues}",
            self.base_url  # 默认URL，可能会显示最近的数据
        ]
        
        data_list = []
        
        for url in urls:
            print(f"尝试URL: {url}")
            # 获取页面内容
            page_content = self.get_page_content(url)
            if not page_content:
                print(f"获取数据失败: {url}")
                continue
            
            # 解析数据
            page_data = self.parse_history_data(page_content)
            if page_data:
                data_list = page_data
                print(f"成功从 {url} 获取 {len(page_data)} 条记录")
                break
        
        if not data_list:
            print("所有URL尝试均失败，无法获取数据")
            return None
        
        # 转换为DataFrame
        df = pd.DataFrame(data_list)
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"shuangseqiu_latest_{len(data_list)}_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        print(f"数据已保存至: {csv_file}")
        
        return df
    
    def crawl_data_directly(self):
        """直接从页面抓取可见的数据"""
        print("开始直接抓取页面可见的双色球数据...")
        
        # 获取页面内容
        page_content = self.get_page_content(self.base_url)
        if not page_content:
            print("获取页面失败")
            return None
        
        soup = BeautifulSoup(page_content, 'html.parser')
        
        # 查找所有行元素
        all_rows = soup.find_all('tr')
        print(f"找到 {len(all_rows)} 行元素")
        
        data_list = []
        
        for row in all_rows:
            try:
                # 检查是否包含期号和日期
                if not (re.search(r'\d{7}', row.text) and re.search(r'\d{4}-\d{2}-\d{2}', row.text)):
                    continue
                
                cells = row.find_all('td')
                if len(cells) < 4:  # 至少需要期号、日期、红球和蓝球
                    continue
                
                # 提取期号
                issue_number = cells[0].text.strip()
                
                # 提取开奖日期
                draw_date = cells[1].text.strip()
                
                # 提取红球号码
                red_balls = []
                # 尝试查找带class的红球元素
                red_ball_spans = cells[2].find_all('span', class_='red_ball')
                if not red_ball_spans:
                    # 如果没有找到，尝试从文本中提取
                    red_text = cells[2].text.strip()
                    red_numbers = re.findall(r'\d{2}', red_text)
                    red_balls = red_numbers[:6]  # 取前6个数字作为红球
                else:
                    for span in red_ball_spans:
                        red_balls.append(span.text.strip())
                
                # 提取蓝球号码
                blue_ball_span = cells[3].find('span', class_='blue_ball')
                if blue_ball_span:
                    blue_ball = blue_ball_span.text.strip()
                else:
                    # 如果没有找到，尝试从文本中提取
                    blue_text = cells[3].text.strip()
                    blue_numbers = re.findall(r'\d{2}', blue_text)
                    blue_ball = blue_numbers[0] if blue_numbers else ""
                
                # 提取其他信息（如果有）
                sales_amount = ""
                if len(cells) > 4:
                    sales_amount = cells[4].text.strip().replace(',', '')
                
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
                    '销售额': sales_amount
                }
                
                # 添加其他可能的信息
                if len(cells) > 5:
                    data_dict['一等奖注数'] = cells[5].text.strip()
                if len(cells) > 6:
                    data_dict['一等奖奖金'] = cells[6].text.strip().replace(',', '')
                if len(cells) > 7:
                    data_dict['二等奖注数'] = cells[7].text.strip()
                if len(cells) > 8:
                    data_dict['二等奖奖金'] = cells[8].text.strip().replace(',', '')
                if len(cells) > 9:
                    data_dict['三等奖注数'] = cells[9].text.strip()
                if len(cells) > 10:
                    data_dict['三等奖奖金'] = cells[10].text.strip().replace(',', '')
                if len(cells) > 11:
                    data_dict['奖池金额'] = cells[11].text.strip().replace(',', '')
                
                data_list.append(data_dict)
                print(f"成功解析期号: {issue_number}")
            except Exception as e:
                print(f"解析行数据异常: {e}")
                continue
        
        print(f"数据抓取完成，共获取 {len(data_list)} 条记录")
        
        if not data_list:
            print("未能抓取到任何数据")
            return None
        
        # 转换为DataFrame
        df = pd.DataFrame(data_list)
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"shuangseqiu_direct_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        print(f"数据已保存至: {csv_file}")
        
        return df

if __name__ == "__main__":
    crawler = ShuangseqiuCrawler()
    
    # 创建数据目录
    os.makedirs("data", exist_ok=True)
    
    # 尝试直接从页面抓取数据
    df_direct = crawler.crawl_data_directly()
    
    # 如果直接抓取失败，尝试抓取最近的数据
    if df_direct is None or len(df_direct) == 0:
        print("直接抓取失败，尝试抓取最近数据...")
        df_latest = crawler.crawl_latest_data(num_issues=100)
    
    # 如果需要抓取全部历史数据，取消下面的注释
    # df_all = crawler.crawl_all_data()
