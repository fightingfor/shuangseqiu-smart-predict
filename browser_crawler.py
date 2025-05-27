#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据浏览器自动化爬虫
用于通过浏览器自动化抓取中彩网双色球历史开奖数据
"""

import os
import time
import pandas as pd
from datetime import datetime
from playwright.sync_api import sync_playwright

class ShuangseqiuBrowserCrawler:
    def __init__(self):
        self.base_url = "https://www.zhcw.com/kjxx/ssq/"
        self.data_dir = "data"
        os.makedirs(self.data_dir, exist_ok=True)
    
    def crawl_data(self, page_count=10):
        """使用浏览器自动化抓取数据"""
        print(f"开始使用浏览器自动化抓取双色球历史数据，计划抓取 {page_count} 页...")
        
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            
            # 访问首页
            print("正在访问双色球开奖结果页面...")
            page.goto(self.base_url)
            page.wait_for_load_state("networkidle")
            
            # 等待页面加载完成
            page.wait_for_selector("tr", timeout=10000)
            
            all_data = []
            current_page = 1
            
            while current_page <= page_count:
                print(f"正在抓取第 {current_page}/{page_count} 页数据...")
                
                # 等待表格数据加载
                page.wait_for_selector("tr", timeout=10000)
                time.sleep(2)  # 额外等待确保数据完全加载
                
                # 提取当前页数据
                page_data = self.extract_page_data(page)
                if page_data:
                    all_data.extend(page_data)
                    print(f"第 {current_page} 页成功提取 {len(page_data)} 条记录")
                else:
                    print(f"第 {current_page} 页未提取到数据")
                
                # 检查是否有下一页
                next_button = page.query_selector("a:has-text('下一页')")
                if not next_button or current_page >= page_count:
                    print("已到达最后一页或达到计划页数")
                    break
                
                # 点击下一页
                next_button.click()
                page.wait_for_load_state("networkidle")
                time.sleep(2)  # 等待页面加载
                
                current_page += 1
            
            browser.close()
        
        # 转换为DataFrame
        if not all_data:
            print("未抓取到任何数据")
            return None
        
        df = pd.DataFrame(all_data)
        
        # 保存为CSV文件
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        csv_file = os.path.join(self.data_dir, f"shuangseqiu_browser_{len(all_data)}_{timestamp}.csv")
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        print(f"数据抓取完成，共获取 {len(all_data)} 条记录")
        print(f"数据已保存至: {csv_file}")
        
        return df
    
    def extract_page_data(self, page):
        """从页面提取数据"""
        data_list = []
        
        # 获取所有数据行
        rows = page.query_selector_all("tr")
        
        for row in rows:
            try:
                # 检查是否是数据行（包含期号和日期）
                row_text = row.inner_text()
                if not (any(c.isdigit() for c in row_text) and "20" in row_text):
                    continue
                
                # 获取所有单元格
                cells = row.query_selector_all("td")
                if len(cells) < 4:  # 至少需要期号、日期、红球和蓝球
                    continue
                
                # 提取期号
                issue_number = cells[0].inner_text().strip()
                
                # 提取开奖日期
                draw_date = cells[1].inner_text().strip()
                
                # 提取红球号码
                red_balls = []
                red_ball_elements = cells[2].query_selector_all(".red_ball")
                if red_ball_elements:
                    for elem in red_ball_elements:
                        red_balls.append(elem.inner_text().strip())
                else:
                    # 尝试从文本中提取
                    red_text = cells[2].inner_text().strip()
                    import re
                    red_numbers = re.findall(r'\d{2}', red_text)
                    red_balls = red_numbers[:6]  # 取前6个数字作为红球
                
                # 提取蓝球号码
                blue_ball_element = cells[3].query_selector(".blue_ball")
                if blue_ball_element:
                    blue_ball = blue_ball_element.inner_text().strip()
                else:
                    # 尝试从文本中提取
                    blue_text = cells[3].inner_text().strip()
                    import re
                    blue_numbers = re.findall(r'\d{2}', blue_text)
                    blue_ball = blue_numbers[0] if blue_numbers else ""
                
                # 提取销售额
                sales_amount = ""
                if len(cells) > 4:
                    sales_amount = cells[4].inner_text().strip().replace(',', '')
                
                # 提取奖项信息
                first_prize_count = ""
                first_prize_amount = ""
                second_prize_count = ""
                second_prize_amount = ""
                third_prize_count = ""
                third_prize_amount = ""
                pool_amount = ""
                
                if len(cells) > 5:
                    first_prize_count = cells[5].inner_text().strip()
                if len(cells) > 6:
                    first_prize_amount = cells[6].inner_text().strip().replace(',', '')
                if len(cells) > 7:
                    second_prize_count = cells[7].inner_text().strip()
                if len(cells) > 8:
                    second_prize_amount = cells[8].inner_text().strip().replace(',', '')
                if len(cells) > 9:
                    third_prize_count = cells[9].inner_text().strip()
                if len(cells) > 10:
                    third_prize_amount = cells[10].inner_text().strip().replace(',', '')
                if len(cells) > 11:
                    pool_amount = cells[11].inner_text().strip().replace(',', '')
                
                # 确保红球有6个
                while len(red_balls) < 6:
                    red_balls.append('')
                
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

if __name__ == "__main__":
    # 安装必要的依赖
    try:
        import playwright
    except ImportError:
        print("正在安装playwright...")
        os.system("pip install playwright")
        os.system("playwright install chromium")
        print("playwright安装完成")
    
    crawler = ShuangseqiuBrowserCrawler()
    
    # 创建数据目录
    os.makedirs("data", exist_ok=True)
    
    # 抓取数据，默认抓取10页
    df = crawler.crawl_data(page_count=10)
