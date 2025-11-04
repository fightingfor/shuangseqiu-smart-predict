#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
双色球历史数据网页展示
用于生成HTML页面展示历史开奖数据
"""

import pandas as pd
import os
import json
import logging
from datetime import datetime
import math

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("web_display.log")
    ]
)
logger = logging.getLogger(__name__)

class WebDisplayGenerator:
    def __init__(self):
        """初始化网页展示生成器"""
        self.data_dir = "data"
        self.web_dir = "web"
        os.makedirs(self.web_dir, exist_ok=True)
        
        self.page_size = 50  # 每页显示50条数据
        
    def load_latest_data(self):
        """加载最新的历史数据"""
        try:
            # 查找最新的数据文件
            data_files = [f for f in os.listdir(self.data_dir) if f.endswith(".csv") and "ssq_history" in f]
            if not data_files:
                raise FileNotFoundError("未找到数据文件")
            
            # 按修改时间排序，选择最新的文件
            latest_file = sorted(data_files, key=lambda x: os.path.getmtime(os.path.join(self.data_dir, x)))[-1]
            data_file = os.path.join(self.data_dir, latest_file)
            
            logger.info(f"使用数据文件: {data_file}")
            self.data = pd.read_csv(data_file)
            
            # 确保期号列是字符串类型
            if "期号" in self.data.columns:
                self.data["期号"] = self.data["期号"].astype(str)
            
            # 按期号降序排列，最新的在前面
            self.data = self.data.sort_values('期号', ascending=False).reset_index(drop=True)
            
            logger.info(f"成功加载数据，共 {len(self.data)} 条记录")
            return True
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            return False
    
    def clean_ball_number(self, ball_number):
        """清理球号，确保为两位字符串格式"""
        try:
            # 如果是字符串且包含小数点，先去除小数点部分
            if isinstance(ball_number, str) and "." in ball_number:
                ball_number = ball_number.split(".")[0]
            
            # 转换为整数
            ball_int = int(float(ball_number))
            
            # 转换为两位字符串
            return str(ball_int).zfill(2)
        except Exception as e:
            logger.error(f"清理球号时出错: {e}, 球号: {ball_number}")
            # 返回一个默认值
            return "01"
    
    def get_weekday_chinese(self, date_str):
        """获取中文星期几"""
        try:
            date_obj = pd.to_datetime(date_str)
            weekdays = ["一", "二", "三", "四", "五", "六", "日"]
            return f"星期{weekdays[date_obj.weekday()]}"
        except:
            return "未知"
    
    def generate_data_json(self):
        """生成数据JSON文件"""
        try:
            # 准备数据
            data_list = []
            
            for _, row in self.data.iterrows():
                # 清理球号格式
                red_balls = {}
                for i in range(1, 7):
                    red_balls[f"红球{i}"] = self.clean_ball_number(row[f"红球{i}"])
                
                blue_ball = self.clean_ball_number(row["蓝球"])
                
                # 获取星期几
                weekday = self.get_weekday_chinese(row["开奖日期"])
                
                data_record = {
                    "期号": str(row["期号"]),
                    "星期": weekday,
                    **red_balls,
                    "蓝球": blue_ball
                }
                
                data_list.append(data_record)
            
            # 保存JSON文件
            json_file = os.path.join(self.web_dir, "lottery_data.json")
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(data_list, f, ensure_ascii=False, indent=2)
            
            logger.info(f"数据JSON文件已生成: {json_file}")
            return True
            
        except Exception as e:
            logger.error(f"生成数据JSON文件时出错: {e}")
            return False
    
    def run(self):
        """运行网页生成"""
        logger.info("开始生成双色球历史数据展示网页所需数据...")
        
        # 加载数据
        if not self.load_latest_data():
            logger.error("加载数据失败")
            return False
        
        # 生成数据JSON文件
        if not self.generate_data_json():
            logger.error("生成数据JSON文件失败")
            return False
        
        logger.info("数据JSON文件生成成功！")
        logger.info(f"请确保 {os.path.join(self.web_dir, 'index.html')} 文件存在且包含正确的HTML、CSS和JavaScript来展示数据。")
        
        return True

def main():
    """主函数"""
    generator = WebDisplayGenerator()
    generator.run()

if __name__ == "__main__":
    main()


