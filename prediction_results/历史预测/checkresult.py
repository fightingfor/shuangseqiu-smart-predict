#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import sys

def extract_numbers_from_line(line):
    """提取一行中的所有 1-2 位数字字符串"""
    return re.findall(r'\d{1,2}', line)

def find_actual_result(lines):
    """从文件中找实际开奖结果，返回 (reds_str_list, blue_str)"""
    for i, line in enumerate(lines):
        if "实际结果" in line:
            nums = extract_numbers_from_line(line)
            if len(nums) >= 7:
                return nums[:6], nums[-1]
            if i + 1 < len(lines):
                nums2 = extract_numbers_from_line(lines[i+1])
                if len(nums2) >= 7:
                    return nums2[:6], nums2[-1]

    for line in lines:
        if '+' in line:
            nums = extract_numbers_from_line(line)
            if len(nums) >= 7:
                return nums[:6], nums[-1]

    for line in lines:
        nums = extract_numbers_from_line(line)
        if len(nums) >= 7:
            return nums[:6], nums[-1]

    return None, None

def normalize_to_int_list(str_list):
    return [int(s) for s in str_list]

def process_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        lines = f.readlines()

    actual_reds_str, actual_blue_str = find_actual_result(lines)
    if not actual_reds_str:
        print("未找到实际开奖结果，退出。")
        return

    actual_reds_int = set(normalize_to_int_list(actual_reds_str))
    actual_blue_int = int(actual_blue_str)

    out_lines = []
    for line in lines:
        orig_line = line.rstrip('\n')
        cleaned = re.sub(r'\s*（.*?）\s*$', '', orig_line)
        cleaned = re.sub(r'\s*\(.*?\)\s*$', '', cleaned)

        nums = extract_numbers_from_line(cleaned)
        if len(nums) >= 7:
            pred_reds = nums[:6]
            pred_blue = nums[-1]
            pred_map = {int(s): s for s in pred_reds}
            pred_blue_int = int(pred_blue)

            red_hits_ints = [n for n in normalize_to_int_list(pred_reds) if n in actual_reds_int]
            blue_hit = pred_blue_int == actual_blue_int

            hit_strings = []
            for s in pred_reds:
                n = int(s)
                if n in actual_reds_int:
                    hit_strings.append(pred_map[n])
            if blue_hit:
                hit_strings.append("+" + pred_blue)  # 蓝球命中时加“+”

            if hit_strings:
                new_line = cleaned + " （" + " ".join(hit_strings) + "）"
            else:
                new_line = cleaned
            out_lines.append(new_line + "\n")
        else:
            out_lines.append(orig_line + "\n")

    with open(filename, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

    print(f"处理完成！结果已写回原文件：{filename}")
    print(f"实际开奖结果（红球）: {', '.join(actual_reds_str)}  蓝球: {actual_blue_str}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python check_hits.py <文件名>")
        sys.exit(1)
    process_file(sys.argv[1])