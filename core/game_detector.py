"""
游戏状态检测模块。

核心改进：用"连续多帧冻结"判定 Game Over，而不是单帧 MSE。
只有连续 N 帧的 MSE 都极低（<1.0），才判定为 Game Over。
这样可以避免正常游戏中的短暂低 MSE 误触发。
"""
import cv2
import numpy as np
from typing import Optional


class GameDetector:
    """检测游戏状态变化（死亡、Game Over）。"""

    def __init__(self):
        self._old_full_frame: Optional[np.ndarray] = None
        self._step_count: int = 0
        self._lives: int = 3
        self._death_cooldown: int = 0

        # Game Over 检测：连续 N 帧 MSE 都 < 阈值
        self._freeze_threshold: float = 1.0
        self._freeze_streak: int = 0
        self._freeze_streak_required: int = 10  # 连续 10 帧冻结才判定
        self._min_steps_before_detect: int = 30

    def reset(self):
        """重置状态（每轮开始时调用）。"""
        self._old_full_frame = None
        self._step_count = 0
        self._lives = 3
        self._death_cooldown = 0
        self._freeze_streak = 0

    def check_game_over(self, score_region: np.ndarray, full_frame: np.ndarray = None) -> bool:
        """
        检测 Game Over（3 条命全部用完）。
        只有连续 N 帧的 MSE 都极低才判定。
        """
        self._step_count += 1

        if self._old_full_frame is None:
            self._old_full_frame = full_frame
            return False

        if self._step_count < self._min_steps_before_detect:
            if full_frame is not None:
                self._old_full_frame = full_frame.copy()
            return False

        if full_frame is None:
            return False

        mse = self._compute_mse(full_frame, self._old_full_frame)
        self._old_full_frame = full_frame.copy()

        if mse < self._freeze_threshold:
            self._freeze_streak += 1
        else:
            self._freeze_streak = 0

        # 连续 N 帧都冻结 = Game Over
        if self._freeze_streak >= self._freeze_streak_required:
            return True
        return False

    def detect_death(self, full_frame: np.ndarray) -> bool:
        """
        检测单次死亡（撞到实线障碍物）。
        死亡时画面剧烈变化（震动/闪烁）。
        """
        if self._death_cooldown > 0:
            self._death_cooldown -= 1
            return False

        if self._old_full_frame is None:
            return False

        mse = self._compute_mse(full_frame, self._old_full_frame)
        # 死亡时 MSE 突增（屏幕震动）
        if mse > 5000:
            self._death_cooldown = 15
            self._lives -= 1
            return True
        return False

    @property
    def lives_remaining(self) -> int:
        return self._lives

    def detect_events(self, state: np.ndarray) -> dict:
        """从多通道状态检测游戏事件。"""
        events = {
            "lightning_detected": False,
            "shield_detected": False,
            "heart_detected": False,
            "octopus_detected": False,
        }

        green_channel = state[-2]
        red_channel = state[-1]

        green_pixels = np.count_nonzero(green_channel)
        red_pixels = np.count_nonzero(red_channel)

        min_item_pixels = 30
        max_item_pixels = 800

        if min_item_pixels < green_pixels < max_item_pixels:
            if green_pixels > 200:
                events["shield_detected"] = True
            else:
                events["lightning_detected"] = True

        if min_item_pixels < red_pixels < max_item_pixels:
            if red_pixels > 250:
                events["octopus_detected"] = True
            else:
                events["heart_detected"] = True

        return events

    @staticmethod
    def _compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
        if img1.shape != img2.shape:
            return float("inf")
        diff = cv2.absdiff(img1, img2)
        return float(np.mean(diff.astype(np.float32) ** 2))
