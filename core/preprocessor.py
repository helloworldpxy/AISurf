"""
图像预处理模块。
将原始 BGR 帧转换为多通道状态表示：
  - 通道 0: 灰度图（障碍物/空间信息）
  - 通道 1: 绿色 HSV 掩码（闪电 + 盾牌）
  - 通道 2: 红色 HSV 掩码（红心 + 章鱼）
"""
import cv2
import numpy as np
from collections import deque
from typing import Tuple
from config.settings import settings


class FramePreprocessor:
    """将原始游戏帧预处理为堆叠的多通道状态。"""

    def __init__(self):
        cfg = settings.preprocessing
        self.frame_size: Tuple[int, int] = cfg.frame_size  # (宽, 高) = (64, 64)
        self.num_stack: int = cfg.frame_stack               # 4
        self.weights: Tuple[float, ...] = cfg.frame_weights
        self.threshold: int = cfg.obstacle_threshold

        # HSV 颜色范围
        self.green_lower = np.array(cfg.green_hsv_lower, dtype=np.uint8)
        self.green_upper = np.array(cfg.green_hsv_upper, dtype=np.uint8)
        self.red_lower1 = np.array(cfg.red_hsv_lower1, dtype=np.uint8)
        self.red_upper1 = np.array(cfg.red_hsv_upper1, dtype=np.uint8)
        self.red_lower2 = np.array(cfg.red_hsv_lower2, dtype=np.uint8)
        self.red_upper2 = np.array(cfg.red_hsv_upper2, dtype=np.uint8)

        # 帧缓冲区：每个通道一个 deque（存储原始单通道帧）
        self._gray_buffer = deque(maxlen=self.num_stack)
        self._green_buffer = deque(maxlen=self.num_stack)
        self._red_buffer = deque(maxlen=self.num_stack)

        # 分数区域缓存（用于 Game Over 检测）
        self._score_region: Tuple[int, int, int, int] = (
            cfg.score_region_x,
            cfg.score_region_y,
            cfg.score_region_w,
            cfg.score_region_h,
        )

    def reset(self):
        """清空所有帧缓冲区（在每轮开始时调用）。"""
        self._gray_buffer.clear()
        self._green_buffer.clear()
        self._red_buffer.clear()

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        处理原始 BGR 帧，返回堆叠状态和分数区域。
        Args:
            frame: 屏幕截取的 BGR 图像，形状 (H, W, 3)
        Returns:
            state: 堆叠状态数组，形状 (3*帧堆叠数, 64, 64) = (12, 64, 64)
            score_region: 灰度分数区域（用于 Game Over 检测），形状 (h, w)
        """
        h, w = frame.shape[:2]
        desired_w = settings.window.desired_width
        desired_h = settings.window.desired_height

        # 需要时缩放到标准尺寸
        if (w, h) != (desired_w, desired_h):
            frame = cv2.resize(frame, (desired_w, desired_h))

        # --- 提取通道 ---
        # 通道 0：灰度图，用于空间/障碍物信息
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 通道 1：绿色掩码（闪电 + 盾牌）
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, self.green_lower, self.green_upper)

        # 通道 2：红色掩码（红心 + 章鱼）
        red_mask1 = cv2.inRange(hsv, self.red_lower1, self.red_upper1)
        red_mask2 = cv2.inRange(hsv, self.red_lower2, self.red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        # --- 提取分数区域（在缩放到 64x64 之前） ---
        sx, sy, sw, sh = self._score_region
        # 限制在帧边界内
        sx = max(0, min(sx, desired_w - 1))
        sy = max(0, min(sy, desired_h - 1))
        sw = max(1, min(sw, desired_w - sx))
        sh = max(1, min(sh, desired_h - sy))
        score_region = gray[sy:sy + sh, sx:sx + sw].copy()

        # --- 将所有通道缩放到 64x64 ---
        gray = cv2.resize(gray, self.frame_size)
        green_mask = cv2.resize(green_mask, self.frame_size)
        red_mask = cv2.resize(red_mask, self.frame_size)

        # 对灰度图应用障碍物阈值
        gray = np.where(gray > self.threshold, 255, gray).astype(np.uint8)

        # 确保掩码类型正确
        green_mask = green_mask.astype(np.uint8)
        red_mask = red_mask.astype(np.uint8)

        # --- 添加到缓冲区 ---
        self._gray_buffer.append(gray)
        self._green_buffer.append(green_mask)
        self._red_buffer.append(red_mask)

        # --- 构建堆叠状态 ---
        state = self._build_stacked_state()

        return state, score_region

    def _build_stacked_state(self) -> np.ndarray:
        """
        从帧缓冲区使用时序加权构建堆叠状态。
        Returns:
            state: 形状 (通道数*帧堆叠数, 64, 64) = (12, 64, 64)
        """
        n = len(self._gray_buffer)
        if n == 0:
            # 缓冲区为空时返回全零
            c, s = 3, self.frame_size[0]
            return np.zeros((c * self.num_stack, s, s), dtype=np.float32)

        # 缓冲区未满时用零帧填充
        padded_gray = self._pad_buffer(self._gray_buffer)
        padded_green = self._pad_buffer(self._green_buffer)
        padded_red = self._pad_buffer(self._red_buffer)

        # 对每个通道进行跨时间加权求和
        gray_weighted = self._weighted_sum(padded_gray)
        green_weighted = self._weighted_sum(padded_green)
        red_weighted = self._weighted_sum(padded_red)

        # 堆叠：(3, 64, 64) — 每个通道的单一加权快照
        stacked = np.stack([gray_weighted, green_weighted, red_weighted], axis=0)

        # 同时堆叠单个帧以保留时序信息
        # 最终形状：(3 * 帧堆叠数, 64, 64) = (12, 64, 64)
        channels = []
        for i in range(self.num_stack):
            channels.append(padded_gray[i])
            channels.append(padded_green[i])
            channels.append(padded_red[i])

        state = np.stack(channels, axis=0).astype(np.float32)
        return state

    def _pad_buffer(self, buf: deque) -> list:
        """
        如果缓冲区未满，用零帧填充。
        返回恰好 num_stack 帧的列表。
        """
        n = len(buf)
        if n >= self.num_stack:
            return list(buf)
        zero_frame = np.zeros(self.frame_size, dtype=np.uint8)
        return [zero_frame] * (self.num_stack - n) + list(buf)

    def _weighted_sum(self, frames: list) -> np.ndarray:
        """计算帧的加权和。"""
        result = np.zeros_like(frames[0], dtype=np.float32)
        for frame, weight in zip(frames, self.weights):
            result += frame.astype(np.float32) * weight
        return np.clip(result, 0, 255).astype(np.uint8)

    def compute_mse(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算两幅图像的均方误差。"""
        if img1 is None or img2 is None:
            return float("inf")
        if img1.shape != img2.shape:
            return float("inf")
        diff = cv2.absdiff(img1, img2)
        diff_sqr = diff.astype(np.float32) ** 2
        return float(np.mean(diff_sqr))
