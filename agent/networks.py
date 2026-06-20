"""
DQN 代理的神经网络定义。
"""
import torch
import torch.nn as nn
from config.settings import settings


class DQNSimple(nn.Module):
    """
    标准 DQN 架构（类似 DeepMind 的 Atari DQN）。
    输入: (batch, 12, 64, 64) — 3 通道 × 4 帧堆叠
    输出: (batch, num_actions) — 每个动作的 Q 值
    """

    def __init__(self, in_channels: int = None, num_actions: int = None):
        super().__init__()
        cfg = settings.preprocessing
        if in_channels is None:
            in_channels = 3 * cfg.frame_stack  # 3 通道 × 4 帧 = 12
        if num_actions is None:
            num_actions = settings.action.num_actions  # 5

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # 动态计算展平后的大小
        self._conv_out_size = self._get_conv_out_size(in_channels)

        self.fc = nn.Sequential(
            nn.Linear(self._conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def _get_conv_out_size(self, in_channels: int) -> int:
        """通过运行虚拟输入计算卷积层的输出大小。"""
        dummy = torch.zeros(1, in_channels, *settings.preprocessing.frame_size)
        out = self.conv(dummy)
        return int(out.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        Args:
            x: 输入张量，形状 (batch, 12, 64, 64)
        Returns:
            Q 值，形状 (batch, 5)
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class DuelingDQN(nn.Module):
    """
    Dueling DQN 架构 — 分离状态价值和优势流。
    通常比普通 DQN 更稳定。
    输入: (batch, 12, 64, 64)
    输出: (batch, num_actions)
    """

    def __init__(self, in_channels: int = None, num_actions: int = None):
        super().__init__()
        cfg = settings.preprocessing
        if in_channels is None:
            in_channels = 3 * cfg.frame_stack
        if num_actions is None:
            num_actions = settings.action.num_actions

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        self._conv_out_size = self._get_conv_out_size(in_channels)

        # 价值流
        self.value_stream = nn.Sequential(
            nn.Linear(self._conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

        # 优势流
        self.advantage_stream = nn.Sequential(
            nn.Linear(self._conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def _get_conv_out_size(self, in_channels: int) -> int:
        dummy = torch.zeros(1, in_channels, *settings.preprocessing.frame_size)
        out = self.conv(dummy)
        return int(out.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.view(x.size(0), -1)

        value = self.value_stream(x)         # (batch, 1)
        advantage = self.advantage_stream(x)  # (batch, num_actions)

        # Q = V(s) + A(s,a) - mean(A(s,a))
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q


def create_network(architecture: str = "dueling", **kwargs) -> nn.Module:
    """
    工厂函数，按名称创建网络。
    Args:
        architecture: "simple" 或 "dueling"
    Returns:
        初始化的 nn.Module。
    """
    networks = {
        "simple": DQNSimple,
        "dueling": DuelingDQN,
    }
    if architecture not in networks:
        raise ValueError(f"Unknown architecture '{architecture}'. Choose from: {list(networks.keys())}")
    return networks[architecture](**kwargs)
