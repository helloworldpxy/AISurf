"""
训练循环管理器。
处理主训练循环、指标跟踪、checkpoint 管理和日志记录。
"""
import os
import time
import numpy as np
from collections import deque
from typing import Optional, Dict

from env.surf_env import SurfEnv
from agent.dqn_agent import DQNAgent
from config.settings import settings


class Trainer:
    """
    管理 Edge Surf 游戏的 DQN 训练循环。

    职责：
    - 运行 episode（reset → step 循环）
    - 跟踪滚动平均存活步数以选择最佳模型
    - 定期保存 checkpoint
    - 记录训练进度
    """

    def __init__(self, env: SurfEnv, agent: DQNAgent):
        self.env = env
        self.agent = agent

        # 指标跟踪
        self.episode_rewards: list = []
        self.episode_steps: list = []
        self.recent_steps: deque = deque(maxlen=settings.training.best_model_window)
        self.best_avg_steps: float = 0.0
        self.start_episode: int = 0

        # 确保模型目录存在
        self._ensure_dirs()

    def _ensure_dirs(self):
        """如果不存在则创建模型和日志目录。"""
        paths = settings.paths
        os.makedirs(paths.models_dir, exist_ok=True)
        os.makedirs(paths.checkpoints_dir, exist_ok=True)
        os.makedirs(paths.logs_dir, exist_ok=True)

    def train(self, resume_from: Optional[str] = None):
        """
        主训练循环。
        Args:
            resume_from: 要恢复训练的 checkpoint 文件路径。
        """
        cfg = settings.training

        # 如果指定了 checkpoint 则恢复训练
        if resume_from and os.path.exists(resume_from):
            info = self.agent.load_checkpoint(resume_from)
            self.start_episode = info["episode"]
            self.best_avg_steps = info["best_reward"]
            print(f"[Trainer] Resumed from episode {self.start_episode}, best avg steps: {self.best_avg_steps:.1f}")

        print(f"\n{'='*60}")
        print(f"  AISurf 训练开始")
        print(f"  轮次: {self.start_episode} → {cfg.num_episodes}")
        print(f"  设备: {self.agent.device}")
        print(f"  Epsilon: {self.agent.epsilon:.3f}")
        print(f"{'='*60}\n")

        try:
            for episode in range(self.start_episode, cfg.num_episodes):
                episode_info = self._run_episode(episode)
                self._post_episode(episode, episode_info)

        except KeyboardInterrupt:
            print("\n\n[Trainer] 训练被用户中断。")
        finally:
            # 退出时始终保存最终模型
            self._save_final_model()
            self.env.close()

    def _run_episode(self, episode: int) -> Dict:
        """
        运行单个训练 episode。
        Returns:
            包含 episode 指标的字典。
        """
        cfg = settings.training
        state = self.env.reset()
        total_reward = 0.0
        step_count = 0
        done = False
        learn_metrics = {}

        while not done:
            # 选择动作
            action = self.agent.select_action(state)

            # 在环境中执行动作
            next_state, reward, done, info = self.env.step(action)

            # 决定存储转换的次数
            # 重要事件多次存储以强调
            repeat = 1
            if done and info.get("game_over"):
                # 3 条命全没了，多次存储
                repeat = 10
            elif info.get("death"):
                # 撞障碍物扣命，多次存储
                repeat = 3
            elif step_count > 700:
                # 存活时间长的 episode 给更多权重
                repeat = 5

            # 存储转换
            self.agent.store_transition(state, action, reward, next_state, done, repeat=repeat)

            # 从回放缓冲区学习
            metrics = self.agent.learn()
            if metrics is not None:
                learn_metrics = metrics

            state = next_state
            total_reward += reward
            step_count += 1

            # 安全措施：episode 时间过长时中断（防止检测失败）
            if step_count >= cfg.max_steps_per_episode:
                break

        return {
            "total_reward": total_reward,
            "steps": step_count,
            "learn_metrics": learn_metrics,
        }

    def _post_episode(self, episode: int, episode_info: Dict):
        """
        处理 episode 后的任务：日志、epsilon 衰减、目标网络更新、checkpoint。
        """
        cfg = settings.training
        steps = episode_info["steps"]
        reward = episode_info["total_reward"]

        # 跟踪指标
        self.episode_rewards.append(reward)
        self.episode_steps.append(steps)
        self.recent_steps.append(steps)

        # 更新 epsilon（探索率衰减）
        self.agent.update_epsilon(episode)

        # 定期更新目标网络
        if (episode + 1) % cfg.target_update_freq == 0:
            self.agent.update_target_network()

        # 计算滚动平均
        avg_steps = np.mean(self.recent_steps) if self.recent_steps else 0

        # Logging
        metrics = episode_info.get("learn_metrics", {})
        loss_str = f"Loss={metrics.get('loss', 0):.4f}" if metrics else "Loss=N/A"
        q_str = f"Q={metrics.get('q_mean', 0):.2f}" if metrics else "Q=N/A"

        print(
            f"Ep {episode+1:>5d} | "
            f"Steps={steps:>5d} | "
            f"AvgSteps={avg_steps:>7.1f} | "
            f"Reward={reward:>7.1f} | "
            f"ε={self.agent.epsilon:.3f} | "
            f"{loss_str} | {q_str}"
        )

        # 检查是否有新的最佳模型
        if len(self.recent_steps) >= cfg.best_model_window and avg_steps > self.best_avg_steps:
            self.best_avg_steps = avg_steps
            self.agent.save_checkpoint(
                settings.paths.best_model_path, episode + 1, self.best_avg_steps
            )
            print(f"  ★ 新最佳模型！平均步数: {avg_steps:.1f}")

        # 定期 checkpoint
        if (episode + 1) % cfg.checkpoint_interval == 0:
            path = os.path.join(
                settings.paths.checkpoints_dir,
                f"checkpoint_ep{episode+1}.pth",
            )
            self.agent.save_checkpoint(path, episode + 1, self.best_avg_steps)

    def _save_final_model(self):
        """保存最终模型和训练摘要。"""
        paths = settings.paths
        self.agent.save_checkpoint(
            paths.final_model_path,
            self.start_episode + len(self.episode_steps),
            self.best_avg_steps,
        )
        print(f"\n[Trainer] 最终模型已保存到: {paths.final_model_path}")
        print(f"[Trainer] 最佳模型已保存到: {paths.best_model_path}")
        print(f"[Trainer] 最佳平均步数: {self.best_avg_steps:.1f}")

        # 保存训练摘要
        self._save_training_log()

    def _save_training_log(self):
        """将训练指标保存到 CSV 文件。"""
        log_path = os.path.join(settings.paths.logs_dir, "training_log.csv")
        try:
            with open(log_path, "w") as f:
                f.write("episode,reward,steps\n")
                for i, (r, s) in enumerate(zip(self.episode_rewards, self.episode_steps)):
                    f.write(f"{i+1},{r:.2f},{s}\n")
            print(f"[Trainer] Training log saved to: {log_path}")
        except Exception as e:
            print(f"[Trainer] Warning: Could not save training log: {e}")
