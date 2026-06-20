"""
DQN 训练的经验回放缓冲区。
存储 (state, action, reward, next_state, done) 转换并支持随机采样。
"""
import random
import numpy as np
from typing import List, Dict, Tuple
from collections import deque


class ReplayBuffer:
    """
    固定大小的循环经验回放缓冲区。
    将转换存储为字典并随机采样批次用于训练。
    """

    def __init__(self, capacity: int = 4096):
        """
        Args:
            capacity: 存储的最大转换数量。
        """
        self.buffer: deque = deque(maxlen=capacity)
        self.capacity = capacity

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """
        存储单个转换。
        Args:
            state: 当前状态，形状 (C, H, W)
            action: 执行的动作（整数索引）
            reward: 获得的奖励
            next_state: 下一状态，形状 (C, H, W)
            done: 回合是否结束
        """
        self.buffer.append({
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "done": done,
        })

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """
        随机采样一个批次的转换。
        Args:
            batch_size: 要采样的转换数量。
        Returns:
            字典，键为: state, action, reward, next_state, done
            每个值都是以 batch_size 为第一维的 numpy 数组。
        """
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"缓冲区有 {len(self.buffer)} 个样本，但请求了 {batch_size} 个。"
            )

        batch = random.sample(list(self.buffer), batch_size)

        states = np.array([t["state"] for t in batch], dtype=np.float32)
        actions = np.array([t["action"] for t in batch], dtype=np.int64)
        rewards = np.array([t["reward"] for t in batch], dtype=np.float32)
        next_states = np.array([t["next_state"] for t in batch], dtype=np.float32)
        dones = np.array([t["done"] for t in batch], dtype=np.float32)

        return {
            "state": states,
            "action": actions,
            "reward": rewards,
            "next_state": next_states,
            "done": dones,
        }

    def __len__(self) -> int:
        return len(self.buffer)

    @property
    def is_ready(self) -> bool:
        """检查缓冲区是否有足够样本进行至少一次批次采样。"""
        return len(self.buffer) > 0
