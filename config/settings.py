"""
AISurf - 集中配置管理
所有可调参数在此定义。
"""
from dataclasses import dataclass, field
from typing import Tuple
import os


@dataclass
class WindowSettings:
    """Edge 浏览器窗口设置。"""
    window_title: str = "edge://surf"
    desired_width: int = 1200
    desired_height: int = 800
    # 裁剪区域：顶部偏移，跳过浏览器 chrome（地址栏、标签页等）
    # 小窗口(800x600): 90 | 中等窗口(1200x800): 110 | 大窗口/全屏: 150
    crop_top: int = 110


@dataclass
class PreprocessingSettings:
    """图像预处理参数。"""
    # 输入神经网络的最终帧尺寸
    frame_size: Tuple[int, int] = (64, 64)
    # 作为单次观测堆叠的帧数
    frame_stack: int = 4
    # 时序堆叠的帧权重（从旧到新）
    frame_weights: Tuple[float, ...] = (1 / 8, 1 / 8, 1 / 4, 1 / 2)
    # 灰度图中障碍物检测的亮度阈值
    obstacle_threshold: int = 205

    # --- HSV 颜色范围（用于掩码提取） ---
    # 绿色：闪电 + 盾牌
    green_hsv_lower: Tuple[int, int, int] = (35, 80, 80)
    green_hsv_upper: Tuple[int, int, int] = (85, 255, 255)
    # 红色：红心 + 章鱼（红色在 HSV 中环绕 H=0/180）
    red_hsv_lower1: Tuple[int, int, int] = (0, 80, 80)
    red_hsv_upper1: Tuple[int, int, int] = (10, 255, 255)
    red_hsv_lower2: Tuple[int, int, int] = (170, 80, 80)
    red_hsv_upper2: Tuple[int, int, int] = (180, 255, 255)

    # 分数区域（用于 Game Over 检测，相对于完整帧）
    score_region_x: int = 361
    score_region_y: int = 62
    score_region_w: int = 78
    score_region_h: int = 25
    # MSE 阈值，低于此值则认为游戏冻结（Game Over）
    game_over_mse_threshold: float = 0.5


@dataclass
class ActionSettings:
    """可用动作及其按键映射。"""
    # 动作空间：5 个动作
    # 0: 左移, 1: 右移, 2: 减速, 3: 加速, 4: 使用闪电加速（F 键）
    num_actions: int = 5
    action_names: Tuple[str, ...] = ("left", "right", "up", "down", "boost")
    # 按键映射（平台相关的 pyautogui 按键名）
    action_keys: Tuple[str, ...] = ("left", "right", "up", "down", "f")


@dataclass
class TrainingSettings:
    """DQN 训练超参数。"""
    # --- 学习 ---
    learning_rate: float = 1e-4
    gamma: float = 0.95  # 折扣因子
    alpha: float = 0.9   # Q 值更新混合比例
    batch_size: int = 128

    # --- Epsilon（探索率） ---
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 500  # 在这么多轮内线性衰减

    # --- 目标网络 ---
    target_update_freq: int = 10  # 每 N 轮更新一次目标网络

    # --- 经验回放 ---
    replay_capacity: int = 4096
    min_replay_size: int = 256  # 达到这么多样本后才开始训练

    # --- 训练循环 ---
    max_steps_per_episode: int = 2000  # 每轮最大步数（安全上限）
    num_episodes: int = 2000           # 总训练轮数
    train_epochs_per_batch: int = 4    # 每次 learn 调用的梯度下降轮数

    # --- 存档 ---
    checkpoint_interval: int = 50      # 每 N 轮保存一次 checkpoint
    best_model_window: int = 20        # 最佳模型评估的滚动窗口大小

    # --- 奖励设计 ---
    reward_alive: float = 1.0
    reward_lightning: float = 5.0
    reward_heart: float = 8.0
    reward_shield: float = 6.0
    reward_boost_gate: float = 3.0
    reward_obstacle_hit: float = -5.0
    reward_octopus_catch: float = -20.0


@dataclass
class PathSettings:
    """文件和目录路径。"""
    project_root: str = field(default_factory=lambda: os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    models_dir: str = ""
    checkpoints_dir: str = ""
    best_model_path: str = ""
    final_model_path: str = ""
    logs_dir: str = ""

    def __post_init__(self):
        root = self.project_root
        self.models_dir = os.path.join(root, "models")
        self.checkpoints_dir = os.path.join(root, "models", "checkpoints")
        self.best_model_path = os.path.join(root, "models", "best_model.pth")
        self.final_model_path = os.path.join(root, "models", "final_model.pth")
        self.logs_dir = os.path.join(root, "logs")


@dataclass
class Settings:
    """Master settings container."""
    window: WindowSettings = field(default_factory=WindowSettings)
    preprocessing: PreprocessingSettings = field(default_factory=PreprocessingSettings)
    action: ActionSettings = field(default_factory=ActionSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    paths: PathSettings = field(default_factory=PathSettings)

    # --- Runtime ---
    frame_rate: float = 30.0
    use_cuda: bool = False  # Default to CPU; auto-detected at runtime
    verbose: bool = True


# Global singleton
settings = Settings()
