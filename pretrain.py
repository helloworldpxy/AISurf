"""
行为克隆预训练脚本。
用玩家的示范数据训练神经网络，使其学会基本操作。
训练好的模型可以作为 RL 训练的起点（warm-start）。

用法:
    conda activate surf
    python pretrain.py                          # 用默认 demos/ 目录
    python pretrain.py --demos demos --epochs 50  # 指定参数
    python pretrain.py --output models/pretrained.pth  # 指定输出路径
"""
import os
import sys
import json
import glob
import random
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config.settings import settings
from agent.networks import create_network


class DemoDataset(Dataset):
    """示范数据集：加载录制的帧图像和对应的动作标签。
    返回 4 帧堆叠的 12 通道状态，与 RL 训练输入一致。"""

    def __init__(self, demos_dir: str, augment: bool = True, stack_frames: int = 4):
        """
        Args:
            demos_dir: 包含多个录制会话的根目录
            augment: 是否进行数据增强（水平翻转）
            stack_frames: 堆叠帧数（与 settings.preprocessing.frame_stack 一致）
        """
        self.stack_frames = stack_frames
        self.augment = augment
        self.sessions_data = []  # [(frame_paths, actions), ...]

        # 遍历所有录制会话
        sessions = sorted(os.listdir(demos_dir))
        for session_name in sessions:
            session_dir = os.path.join(demos_dir, session_name)
            labels_path = os.path.join(session_dir, "labels.json")
            frames_dir = os.path.join(session_dir, "frames")

            if not os.path.exists(labels_path):
                continue

            with open(labels_path, "r", encoding="utf-8") as f:
                labels = json.load(f)

            # 将动作事件对齐到帧
            actions_by_frame = {}
            for event in labels.get("actions", []):
                frame_idx = event["frame"]
                action = event["action"]
                actions_by_frame[frame_idx] = action

            # 为每个帧文件找到对应动作
            frame_files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
            valid_frames = []
            valid_actions = []

            for frame_path in frame_files:
                filename = os.path.basename(frame_path)
                frame_idx = int(filename.replace("frame_", "").replace(".png", ""))

                if frame_idx in actions_by_frame:
                    action = actions_by_frame[frame_idx]
                elif actions_by_frame:
                    closest = min(actions_by_frame.keys(), key=lambda k: abs(k - frame_idx))
                    action = actions_by_frame[closest]
                else:
                    continue

                if 0 <= action < settings.action.num_actions:
                    valid_frames.append(frame_path)
                    valid_actions.append(action)

            if len(valid_frames) >= stack_frames:
                self.sessions_data.append((valid_frames, valid_actions))

        # 计算总样本数（每个 session 可以生成 len - stack_frames + 1 个样本）
        self.total_samples = sum(
            len(frames) - stack_frames + 1 for frames, _ in self.sessions_data
        )
        # 构建索引映射
        self.index_map = []
        for session_idx, (frames, actions) in enumerate(self.sessions_data):
            for start in range(len(frames) - stack_frames + 1):
                self.index_map.append((session_idx, start))

        print(f"[数据集] 加载了 {len(self.sessions_data)} 个录制会话")
        print(f"[数据集] 共 {self.total_samples} 个训练样本（{stack_frames} 帧堆叠）")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        session_idx, start = self.index_map[idx]
        frames, actions = self.sessions_data[session_idx]

        # 读取 stack_frames 帧
        channels = []
        for i in range(self.stack_frames):
            frame_path = frames[start + i]
            img = cv2.imread(frame_path)
            if img is None:
                img = np.zeros((64, 64, 3), dtype=np.uint8)

            # 分离通道（BGR格式：B=灰度, G=绿掩码, R=红掩码）
            gray = img[:, :, 0].astype(np.float32) / 255.0    # B 通道 = 灰度
            green = img[:, :, 1].astype(np.float32) / 255.0   # G 通道 = 绿掩码
            red = img[:, :, 2].astype(np.float32) / 255.0     # R 通道 = 红掩码

            # 数据增强：水平翻转
            if self.augment and self._flip:
                red = np.flip(red, axis=1).copy()
                green = np.flip(green, axis=1).copy()
                gray = np.flip(gray, axis=1).copy()

            channels.extend([gray, green, red])

        # 最后一帧的动作作为标签
        action = actions[start + self.stack_frames - 1]

        # 翻转动作
        if self.augment and self._flip:
            if action == 0:
                action = 1
            elif action == 1:
                action = 0

        # 堆叠为 (12, 64, 64)
        state = np.stack(channels, axis=0)
        return torch.FloatTensor(state), action

    @property
    def _flip(self):
        return random.random() > 0.5


def pretrain(args):
    """行为克隆预训练主函数。"""
    print("=" * 50)
    print("  AISurf 行为克隆预训练")
    print("=" * 50)

    # 加载数据集
    dataset = DemoDataset(args.demos, augment=True)
    if len(dataset) == 0:
        print("[错误] 没有找到示范数据！请先运行 demo_recorder.py 录制。")
        sys.exit(1)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    # 创建网络（与 RL 训练一致：12 通道输入 = 3 通道 × 4 帧堆叠）
    device = torch.device("cpu")
    net = create_network(args.architecture).to(device)

    # 如果有已训练的模型，继续训练
    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if "policy_net_state_dict" in checkpoint:
            net.load_state_dict(checkpoint["policy_net_state_dict"])
        else:
            net.load_state_dict(checkpoint)
        print(f"[预训练] 从 {args.resume} 加载模型")

    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    print(f"[预训练] 网络参数: {sum(p.numel() for p in net.parameters()):,}")
    print(f"[预训练] 样本数: {len(dataset)}")
    print(f"[预训练] 批次大小: {args.batch_size}")
    print(f"[预训练] 训练轮数: {args.epochs}")
    print()

    # 训练循环
    best_loss = float("inf")
    for epoch in range(args.epochs):
        net.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_states, batch_actions in dataloader:
            batch_states = batch_states.to(device)
            batch_actions = batch_actions.to(device)

            # 前向传播
            q_values = net(batch_states)
            loss = criterion(q_values, batch_actions)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            # 计算准确率
            predicted = q_values.argmax(dim=1)
            correct += (predicted == batch_actions).sum().item()
            total += batch_actions.size(0)

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total * 100 if total > 0 else 0

        print(f"Epoch {epoch+1:>3d}/{args.epochs} | Loss={avg_loss:.4f} | 准确率={accuracy:.1f}%")

        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            torch.save(net.state_dict(), args.output)
            print(f"  ★ 最佳模型已保存: {args.output}")

    # 保存为 checkpoint 格式（方便 main.py 加载）
    checkpoint_path = args.output.replace(".pth", "_checkpoint.pth")
    checkpoint = {
        "episode": 0,
        "learn_steps": 0,
        "epsilon": settings.training.epsilon_start,  # RL 训练时会重新衰减
        "best_reward": 0.0,
        "policy_net_state_dict": net.state_dict(),
        "target_net_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"\n[预训练] Checkpoint 已保存: {checkpoint_path}")
    print(f"[预训练] 最终 Loss: {best_loss:.4f}")
    print(f"\n[预训练] 下一步：用 RL 继续训练：")
    print(f"  python main.py train --resume {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description="AISurf 行为克隆预训练")
    parser.add_argument("--demos", type=str, default="demos", help="示范数据目录")
    parser.add_argument("--output", type=str, default="models/pretrained.pth", help="输出模型路径")
    parser.add_argument("--resume", type=str, default=None, help="从已有模型继续训练")
    parser.add_argument("--architecture", type=str, default="dueling", help="网络架构 (simple/dueling)")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")

    args = parser.parse_args()
    pretrain(args)


if __name__ == "__main__":
    main()
