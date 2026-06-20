"""
AISurf - Edge Surf 游戏的 AI 代理

主入口。
支持三种模式：
  - train: 训练新模型（或从 checkpoint 恢复）
  - play:  观看训练好的模型玩游戏
  - plot:  绘制训练曲线

用法:
    python main.py train                  # 从头开始训练
    python main.py train --resume path    # 从 checkpoint 恢复
    python main.py play --model path      # 观看训练好的模型
    python main.py plot                   # 绘制训练曲线
"""
import sys
import argparse
import time

from config.settings import settings
from core.input_controller import InputController
from env.surf_env import SurfEnv
from agent.dqn_agent import DQNAgent
from trainer.trainer import Trainer


def cmd_train(args):
    """训练模式：开始或恢复训练。"""
    print("=" * 60)
    print("  AISurf - 训练模式")
    print("=" * 60)

    # 初始化环境
    env = SurfEnv()
    env.setup()

    # 如果指定了训练轮数，覆盖 settings
    if args.episodes is not None:
        settings.training.num_episodes = args.episodes

    # 初始化代理
    agent = DQNAgent(architecture="dueling")

    # 如果指定了则加载预训练模型
    if args.model:
        agent.load_model(args.model)
        print(f"[Main] 已加载预训练模型: {args.model}")

    # 初始化训练器并开始训练
    trainer = Trainer(env, agent)
    trainer.train(resume_from=args.resume)


def cmd_play(args):
    """播放模式：观看训练好的模型玩游戏。"""
    print("=" * 60)
    print("  AISurf - 播放模式")
    print("=" * 60)

    if not args.model:
        # 默认使用最佳模型
        args.model = settings.paths.best_model_path

    # 初始化环境
    env = SurfEnv()
    env.setup()

    # 初始化代理
    agent = DQNAgent(architecture="dueling")
    agent.load_checkpoint(args.model)
    agent.epsilon = 0.0  # 不探索 — 纯利用
    agent.policy_net.eval()

    print(f"\n[Play] 观看模型游戏中... 按 Ctrl+C 停止。")
    print(f"[Play] 已加载模型: {args.model}")

    episode = 0
    try:
        while True:
            episode += 1
            state = env.reset()
            total_reward = 0.0
            steps = 0
            done = False

            while not done:
                action = agent.select_action(state)
                state, reward, done, info = env.step(action)
                total_reward += reward
                steps += 1

            print(f"[Play] 第 {episode} 轮: 步数={steps}, 奖励={total_reward:.1f}")

    except KeyboardInterrupt:
        print("\n[Play] 已停止。")
    finally:
        env.close()


def cmd_plot(args):
    """绘制训练曲线。"""
    from utils.visualization import plot_training_curves, print_training_summary
    if args.summary:
        print_training_summary(args.log)
    else:
        plot_training_curves(log_path=args.log, save_path=args.save)


def cmd_pretrain(args):
    """行为克隆预训练。"""
    from pretrain import pretrain
    pretrain(args)


def main():
    parser = argparse.ArgumentParser(
        description="AISurf - Edge Surf 游戏的 AI 代理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="要运行的命令")

    # 预训练子命令
    pretrain_parser = subparsers.add_parser("pretrain", help="用示范数据行为克隆预训练")
    pretrain_parser.add_argument("--demos", type=str, default="demos", help="示范数据目录")
    pretrain_parser.add_argument("--output", type=str, default="models/pretrained.pth", help="输出模型路径")
    pretrain_parser.add_argument("--resume", type=str, default=None, help="从已有模型继续训练")
    pretrain_parser.add_argument("--architecture", type=str, default="dueling", help="网络架构")
    pretrain_parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    pretrain_parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    pretrain_parser.add_argument("--lr", type=float, default=1e-3, help="学习率")

    # 训练子命令
    train_parser = subparsers.add_parser("train", help="训练 AI 代理")
    train_parser.add_argument("--resume", type=str, default=None, help="要恢复的 checkpoint 路径")
    train_parser.add_argument("--model", type=str, default=None, help="预训练模型权重路径")
    train_parser.add_argument("--episodes", type=int, default=None, help="训练轮数（覆盖 settings 中的 num_episodes）")

    # 播放子命令
    play_parser = subparsers.add_parser("play", help="观看训练好的代理玩游戏")
    play_parser.add_argument("--model", type=str, default=None, help="模型 checkpoint 路径")

    # 绘图子命令
    plot_parser = subparsers.add_parser("plot", help="绘制训练进度")
    plot_parser.add_argument("--log", type=str, default=None, help="training_log.csv 的路径")
    plot_parser.add_argument("--save", type=str, default=None, help="保存图表到文件（如 plot.png）")
    plot_parser.add_argument("--summary", action="store_true", help="打印文本摘要而非图表")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "play":
        cmd_play(args)
    elif args.command == "plot":
        cmd_plot(args)
    elif args.command == "pretrain":
        cmd_pretrain(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
