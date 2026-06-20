"""
训练进度可视化工具。
生成训练曲线和摘要图表。
"""
import os
import csv
import numpy as np
from typing import List, Optional
from config.settings import settings


def plot_training_curves(log_path: Optional[str] = None, save_path: Optional[str] = None):
    """
    从 CSV 日志文件绘制训练奖励和步数曲线。
    需要 matplotlib（可选依赖）。
    Args:
        log_path: training_log.csv 的路径。如果为 None，使用默认日志目录。
        save_path: 保存图表图像的路径。如果为 None，交互式显示。
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[可视化] 未安装 matplotlib。请安装: pip install matplotlib")
        return

    if log_path is None:
        log_path = os.path.join(settings.paths.logs_dir, "training_log.csv")

    if not os.path.exists(log_path):
        print(f"[可视化] 日志文件未找到: {log_path}")
        return

    # 读取 CSV
    episodes, rewards, steps = [], [], []
    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            steps.append(int(row["steps"]))

    if not episodes:
        print("[可视化] 没有数据可绘制。")
        return

    # 计算滚动平均
    window = min(20, len(episodes))
    avg_rewards = _rolling_average(rewards, window)
    avg_steps = _rolling_average(steps, window)

    # 创建图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("AISurf 训练进度", fontsize=14)

    # 绘制奖励
    ax1.plot(episodes, rewards, alpha=0.3, color="blue", label="每轮奖励")
    ax1.plot(episodes, avg_rewards, color="blue", linewidth=2, label=f"平均奖励 ({window} 轮)")
    ax1.set_ylabel("总奖励")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 绘制步数
    ax2.plot(episodes, steps, alpha=0.3, color="green", label="每轮步数")
    ax2.plot(episodes, avg_steps, color="green", linewidth=2, label=f"平均步数 ({window} 轮)")
    ax2.set_ylabel("存活步数")
    ax2.set_xlabel("轮次")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[可视化] 图表已保存到: {save_path}")
    else:
        plt.show()


def _rolling_average(data: list, window: int) -> list:
    """计算给定窗口大小的滚动平均。"""
    if len(data) < window:
        return data
    result = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        result.append(np.mean(data[start:i + 1]))
    return result


def print_training_summary(log_path: Optional[str] = None):
    """打印训练进度的文本摘要。"""
    if log_path is None:
        log_path = os.path.join(settings.paths.logs_dir, "training_log.csv")

    if not os.path.exists(log_path):
        print("[摘要] 未找到训练日志。")
        return

    episodes, rewards, steps = [], [], []
    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            steps.append(int(row["steps"]))

    if not episodes:
        print("[摘要] 没有数据。")
        return

    print(f"\n{'='*50}")
    print(f"  训练摘要")
    print(f"{'='*50}")
    print(f"  总轮次:          {len(episodes)}")
    print(f"  平均奖励:        {np.mean(rewards):.2f}")
    print(f"  最高奖励:        {np.max(rewards):.2f}")
    print(f"  平均步数:        {np.mean(steps):.1f}")
    print(f"  最高步数:        {np.max(steps)}")
    print(f"  最近 20 轮平均步数: {np.mean(steps[-20:]):.1f}")
    print(f"{'='*50}\n")
