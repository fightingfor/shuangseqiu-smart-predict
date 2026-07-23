import subprocess
import datetime
import os
import sys

def run_script(script_name, cwd=None):
    print(f"Running {script_name}...")
    # Use sys.executable to run with the current Python interpreter environment (e.g. venv)
    process = subprocess.run([sys.executable, script_name], capture_output=True, text=True, cwd=cwd)
    print(process.stdout)
    if process.stderr:
        print(f"Error in {script_name}:\n{process.stderr}")
    print(f"Finished {script_name}.")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    print("=== 系统集成运行 ===")
    print("运行时间: {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    
    # 1. 获取最新数据
    print("\n1. 获取最新开奖数据...")
    run_script("api_data_crawler_incremental.py", cwd=script_dir)
    
    # 2. 分析数据
    print("\n2. 分析历史数据...")
    run_script("data_analysis_fixed.py", cwd=script_dir)
    
    # 2.5. 更新动态权重 (重要：基于最新数据回测)
    print("\n2.5. 更新动态权重...")
    run_script("algorithm_backtest.py", cwd=script_dir)
    
    # 3. 生成预测
    print("\n3. 生成预测结果...")
    run_script("prediction_algorithm_final.py", cwd=script_dir)
    
    # 4. 管理预测历史
    print("\n4. 管理预测历史...")
    run_script("prediction_history.py", cwd=script_dir)

    # 5. 更新网页数据
    print("\n5. 更新网页数据...")
    run_script("web_display.py", cwd=script_dir)

    print("\n=== 所有脚本执行完成 ===")


