"""
DQN 代理模块。
实现核心代理逻辑：动作选择、学习和模型管理。
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import Optional, Dict

from agent.networks import create_network, DuelingDQN
from agent.replay_buffer import ReplayBuffer
from config.settings import settings


class DQNAgent:
    """
    深度 Q 网络代理，包含：
    - Epsilon-贪心探索
    - 目标网络（用于稳定的 Q 值估计）
    - 经验回放缓冲区
    - Checkpoint 保存/加载
    """

    def __init__(self, architecture: str = "dueling"):
        """
        Args:
            architecture: 使用的网络架构（"simple" 或 "dueling"）。
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        settings.use_cuda = torch.cuda.is_available()

        # 网络
        self.policy_net = create_network(architecture).to(self.device)
        self.target_net = create_network(architecture).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器和损失函数
        self.optimizer = optim.Adam(
            self.policy_net.parameters(), lr=settings.training.learning_rate
        )
        self.criterion = nn.SmoothL1Loss()  # Huber 损失 — 比 MSE 更稳定

        # 经验回放
        self.memory = ReplayBuffer(capacity=settings.training.replay_capacity)

        # Epsilon
        self.epsilon = settings.training.epsilon_start

        # 计数器
        self.trained_episodes = 0
        self.learn_steps = 0

        print(f"[DQNAgent] Using device: {self.device}")
        print(f"[DQNAgent] Architecture: {architecture}")
        print(f"[DQNAgent] Network parameters: {sum(p.numel() for p in self.policy_net.parameters()):,}")

    def select_action(self, state: np.ndarray) -> int:
        """
        使用 epsilon-贪心策略选择动作。
        Args:
            state: 当前状态，形状 (12, 64, 64)
        Returns:
            动作索引 (0-4)
        """
        if random.random() < self.epsilon:
            return random.randint(0, settings.action.num_actions - 1)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return int(q_values.argmax(dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        repeat: int = 1,
    ):
        """
        在回放缓冲区中存储一个或多个转换的副本。
        Args:
            repeat: 存储次数（对重要事件如死亡时有用）。
        """
        for _ in range(repeat):
            self.memory.push(state, action, reward, next_state, done)

    def learn(self) -> Optional[Dict[str, float]]:
        """
        执行一次学习步骤：采样一个批次并更新策略网络。
        Returns:
            包含训练指标的字典，样本不足时返回 None。
        """
        cfg = settings.training

        if len(self.memory) < cfg.min_replay_size:
            return None

        batch = self.memory.sample(cfg.batch_size)

        states = torch.FloatTensor(batch["state"]).to(self.device)
        actions = torch.LongTensor(batch["action"]).to(self.device)
        rewards = torch.FloatTensor(batch["reward"]).to(self.device)
        next_states = torch.FloatTensor(batch["next_state"]).to(self.device)
        dones = torch.FloatTensor(batch["done"]).to(self.device)

        # 当前动作的 Q 值
        q_values = self.policy_net(states)
        q_taken = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # 目标 Q 值（使用目标网络保证稳定性）
        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            next_q_max = next_q_values.max(dim=1)[0]
            # 终止状态的目标就是奖励
            target = rewards + cfg.gamma * next_q_max * (1 - dones)

        # 计算损失并更新
        loss = self.criterion(q_taken, target)

        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪以保证稳定性
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.learn_steps += 1

        return {
            "loss": loss.item(),
            "q_mean": q_taken.mean().item(),
            "epsilon": self.epsilon,
        }

    def update_target_network(self):
        """将策略网络权重复制到目标网络。"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def update_epsilon(self, episode: int):
        """根据轮次线性衰减 epsilon。"""
        cfg = settings.training
        decay_rate = (cfg.epsilon_start - cfg.epsilon_end) / cfg.epsilon_decay_episodes
        self.epsilon = max(
            cfg.epsilon_end,
            cfg.epsilon_start - decay_rate * episode,
        )

    def save_checkpoint(self, path: str, episode: int, best_reward: float = 0.0):
        """
        保存训练 checkpoint。
        Args:
            path: 保存文件路径。
            episode: 当前轮次。
            best_reward: 到目前为止的最佳平均奖励。
        """
        checkpoint = {
            "episode": episode,
            "learn_steps": self.learn_steps,
            "epsilon": self.epsilon,
            "best_reward": best_reward,
            "policy_net_state_dict": self.policy_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(checkpoint, path)
        print(f"[DQNAgent] Checkpoint 已保存: {path}")

    def load_checkpoint(self, path: str) -> Dict:
        """
        加载训练 checkpoint。
        Args:
            path: 要加载的文件路径。
        Returns:
            包含 episode、best_reward 等的字典。
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint 未找到: {path}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.learn_steps = checkpoint.get("learn_steps", 0)
        self.epsilon = checkpoint.get("epsilon", settings.training.epsilon_end)

        print(f"[DQNAgent] Checkpoint 已加载: {path}")
        return {
            "episode": checkpoint.get("episode", 0),
            "best_reward": checkpoint.get("best_reward", 0.0),
        }

    def load_model(self, path: str):
        """仅加载模型权重（用于推理/预训练模型）。"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if "policy_net_state_dict" in checkpoint:
            self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
            self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        else:
            # 假设是原始 state dict
            self.policy_net.load_state_dict(checkpoint)
            self.target_net.load_state_dict(checkpoint)
        self.policy_net.eval()
        self.target_net.eval()
        print(f"[DQNAgent] 模型已加载: {path}")
