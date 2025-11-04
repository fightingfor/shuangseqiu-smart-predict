# -*- coding: utf-8 -*-
import os
import re
import glob
import datetime
import random
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from statsmodels.tsa.arima.model import ARIMA

# ========== 基本设置 ==========
now = datetime.datetime.now()
today_str = now.strftime("%Y%m%d")
OUTPUT_FILE = f"predictions_{today_str}.txt"
DATA_DIR = "data"  # 你的数据目录
random.seed(today_str)  # 每天固定种子（同一天多次运行结果一致）

# ========== 工具函数 ==========
def pick_latest_history_csv(data_dir=DATA_DIR):
    """在 data/ (含子目录) 里挑选最新的历史数据 CSV。
    优先用文件名中的时间戳(如 ssq_history_1902_20250820144937.csv)，失败则用文件修改时间。"""
    candidates = glob.glob(os.path.join(data_dir, "**", "ssq_history_*_*.csv"), recursive=True)
    if not candidates:
        candidates = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    if not candidates:
        raise FileNotFoundError(f"未在 {data_dir} 里找到任何 CSV 文件")

    def ts_from_name(path):
        fname = os.path.basename(path)
        m = re.search(r"ssq_history_\d+_(\d{14})\.csv$", fname)
        return m.group(1) if m else None

    def sort_key(path):
        ts = ts_from_name(path)
        if ts:
            return ("name_ts", ts)  # 直接按字符串时间戳比较
        # 兜底：按修改时间
        return ("mtime", datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y%m%d%H%M%S"))

    latest = max(candidates, key=sort_key)
    return latest

def try_read_csv(path):
    """更健壮的读取：优先 utf-8-sig，再 utf-8，最后 gbk。"""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    # 最后一次异常抛出
    return pd.read_csv(path)  # 让它报出真实错误

def fmt_line(reds, blue):
    """输出格式：两位数+号分隔，例如 `01 05 12 18 22 33 + 06`"""
    reds = sorted(int(x) for x in reds)
    blue = int(blue)
    return f"{' '.join(f'{x:02d}' for x in reds)} + {blue:02d}"

def pick_unique(nums, k, lo, hi, exclude=None):
    """从区间[lo,hi]里随机补足到k个不重复数字；可排除 exclude 集合。"""
    s = sorted(set(int(x) for x in nums))
    ex = set() if exclude is None else set(int(x) for x in exclude)
    pool = [x for x in range(lo, hi + 1) if x not in s and x not in ex]
    random.shuffle(pool)
    while len(s) < k and pool:
        s.append(pool.pop())
    if len(s) < k:  # 理论不会触发，兜底强补
        for x in range(lo, hi + 1):
            if x not in s and x not in ex:
                s.append(x)
                if len(s) == k:
                    break
    return sorted(s)

def sanitize_reds(reds):
    """确保红球 1..33 且 6个唯一、升序，输出纯 Python int 列表。"""
    reds = [max(1, min(33, int(round(x)))) for x in reds]
    reds = pick_unique(reds, 6, 1, 33)
    return reds

def sanitize_blue(blue):
    """确保蓝球 1..16，输出纯 Python int。"""
    return max(1, min(16, int(round(blue))))

# ========== 读取最新数据 ==========
latest_csv = pick_latest_history_csv(DATA_DIR)
df = try_read_csv(latest_csv)

# 列名（与你的CSV一致）
red_cols = ["红球1", "红球2", "红球3", "红球4", "红球5", "红球6"]
blue_col = "蓝球"
reds_arr = df[red_cols].to_numpy()
blues_arr = df[blue_col].to_numpy()

# ========== 6. 马尔可夫链 / 转移概率 ==========
def predict_markov(reds_arr, blues_arr, groups=5):
    transitions = {i: Counter() for i in range(1, 34)}
    for i in range(len(reds_arr) - 1):
        cur = set(int(x) for x in reds_arr[i])
        nxt = [int(x) for x in reds_arr[i + 1]]
        for num in cur:
            transitions[num].update(nxt)

    out = []
    for _ in range(groups):
        start = random.randint(1, 33)
        chain = [start]
        for _step in range(20):
            cand = transitions.get(chain[-1], Counter())
            if cand:
                nums, weights = zip(*cand.items())
                nxt = random.choices(nums, weights=weights, k=1)[0]
            else:
                nxt = random.randint(1, 33)
            if nxt not in chain:
                chain.append(nxt)
            if len(chain) >= 10:
                break
        reds = sanitize_reds(chain[:6])
        blue = sanitize_blue(random.randint(1, 16))
        out.append((reds, blue))
    return out

# ========== 7. 时间序列建模（ARIMA，玩具演示） ==========
def predict_time_series(df, groups=5):
    red_preds = []
    for col in red_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        try:
            model = ARIMA(series, order=(1, 1, 1)).fit(method_kwargs={"warn_convergence": False})
            pred = model.forecast(1).iloc[0]
        except Exception:
            pred = random.randint(1, 33)
        red_preds.append(int(round(pred)))
    base_reds = sanitize_reds(red_preds)

    blue_series = pd.to_numeric(df[blue_col], errors="coerce").dropna()
    try:
        blue_model = ARIMA(blue_series, order=(1, 1, 1)).fit(method_kwargs={"warn_convergence": False})
        blue_pred = sanitize_blue(blue_model.forecast(1).iloc[0])
    except Exception:
        blue_pred = sanitize_blue(random.randint(1, 16))

    out = []
    for _ in range(groups):
        reds = base_reds[:]
        for _rep in range(random.randint(0, 2)):  # 轻微扰动
            drop_idx = random.randrange(len(reds))
            dropped = reds.pop(drop_idx)
            reds = pick_unique(reds, 6, 1, 33, exclude={dropped})
        out.append((sorted(reds), blue_pred))
    return out

# ========== 8. 聚类分析 ==========
def predict_cluster(reds_arr, groups=5, n_clusters=5):
    X = np.sort(reds_arr.astype(int), axis=1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)  # n_init=10 兼容性更好
    kmeans.fit(X)
    centers = kmeans.cluster_centers_

    out = []
    for c in centers[:groups]:
        reds = sanitize_reds([int(round(v)) for v in c])
        blue = sanitize_blue(random.randint(1, 16))
        out.append((reds, blue))
    return out

# ========== 9. 遗传算法 / 蒙特卡洛（频率加权 + 拉普拉斯平滑） ==========
def predict_genetic_mc(reds_arr, blues_arr, groups=5):
    red_counts = Counter(int(x) for x in reds_arr.flatten())
    blue_counts = Counter(int(x) for x in blues_arr)

    red_weights = np.array([red_counts.get(i, 0) + 1 for i in range(1, 34)], dtype=float)
    blue_weights = np.array([blue_counts.get(i, 0) + 1 for i in range(1, 17)], dtype=float)
    red_probs = (red_weights / red_weights.sum()).tolist()
    blue_probs = (blue_weights / blue_weights.sum()).tolist()

    out = []
    for _ in range(groups):
        chosen_reds = []
        pool = list(range(1, 34))
        probs = red_probs[:]
        for _k in range(6):  # 无放回抽样
            pick = random.choices(pool, weights=probs, k=1)[0]
            chosen_reds.append(pick)
            idx = pool.index(pick)
            pool.pop(idx)
            probs.pop(idx)
        reds = sanitize_reds(chosen_reds)

        blue = random.choices(list(range(1, 17)), weights=blue_probs, k=1)[0]
        blue = sanitize_blue(blue)
        out.append((reds, blue))
    return out

# ========== 运行并写出 ==========
sections = [
    ("马尔可夫链法", predict_markov(reds_arr, blues_arr, groups=5)),
    ("时间序列建模法", predict_time_series(df, groups=5)),
    ("聚类分析法",   predict_cluster(reds_arr, groups=5, n_clusters=5)),
    ("遗传算法/蒙特卡洛法", predict_genetic_mc(reds_arr, blues_arr, groups=5)),
]

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    header = [
        f"生成时间: {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"源数据文件(路径): {os.path.abspath(latest_csv)}",
        f"源数据文件(文件名): {os.path.basename(latest_csv)}",
        "-" * 40,
        "",
    ]
    f.write("\n".join(header))

    for title, sets in sections:
        # 组标题（算法名）
        f.write(f"\n")
        print(f"\n")
        # 每行也带上算法名，便于追溯
        for i, (r, b) in enumerate(sets, 1):
            line = f"[{title}] 第{i}组: {fmt_line(r, b)}"
            print(line)
            f.write(line + "\n")
        f.write("\n")

print(f"\n预测结果已保存到 {OUTPUT_FILE}\n（使用数据文件：{latest_csv}）")