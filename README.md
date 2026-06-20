# 🏄 AISurf

> 使用深度强化学习让 AI 自动玩 [Edge Surf](edge://surf) 小游戏。

[English](#english) | **中文**

---

## ⚠️ 许可声明

本项目采用 **PolyForm Noncommercial License 1.0.0** 许可。

**未经授权，禁止在比赛中使用。** 详见 [LICENSE](LICENSE)。

如需将本项目用于商业用途或比赛，必须获得作者的明确书面许可。

## 概述

AISurf 使用 **Dueling DQN（深度 Q 网络）** 架构，让 AI 自主学习并玩 Edge 浏览器自带的 Surf 小游戏。

采用**双数据源架构**：
- **截屏（mss）** → 图像预处理 → 神经网络输入（AI "看"画面决策）
- **Selenium DOM** → 精确读取分数/生命/加速/盾牌 → 奖励计算 + Game Over 检测

### 核心特性

- **多通道状态表示**：结合灰度图（障碍物检测）和 HSV 颜色掩码（道具/敌人识别）
- **Selenium DOM 读取**：精确获取游戏状态，不再靠"猜"判断 Game Over
- **Dueling DQN 架构**：比普通 DQN 训练更稳定
- **5 动作空间**：左移、右移、减速、加速、使用闪电（F 键）
- **3 条命系统**：撞障碍物扣命但继续游戏，3 条命全没才重启
- **奖励塑形**：基于真实分数变化和生命数量精确计算
- **行为克隆预训练**：可用示范数据预训练，再 RL 微调

## 项目结构

```
AISurf/
├── config/
│   └── settings.py              # 集中配置管理
├── core/
│   ├── capture.py               # 截屏（mss / dxcam）
│   ├── preprocessor.py          # 多通道图像预处理
│   ├── game_state.py            # Selenium DOM 状态读取
│   ├── game_detector.py         # 游戏状态检测（死亡/事件）
│   └── input_controller.py      # 键盘输入控制（pyautogui）
├── agent/
│   ├── networks.py              # 神经网络定义（DQN / Dueling DQN）
│   ├── replay_buffer.py         # 经验回放缓冲区
│   └── dqn_agent.py             # DQN 代理逻辑
├── env/
│   └── surf_env.py              # Gym 风格游戏环境（截屏+DOM）
├── trainer/
│   └── trainer.py               # 训练循环管理
├── utils/
│   ├── logger.py                # 日志工具
│   └── visualization.py         # 训练曲线可视化
├── models/                      # 模型权重目录
│   ├── checkpoints/             # 自动存档
│   ├── best_model.pth           # 最佳表现模型
│   └── final_model.pth          # 最终训练模型
├── demos/                       # 示范录制数据
├── logs/                        # 训练日志
├── main.py                      # 入口
├── pretrain.py                  # 行为克隆预训练
├── demo_recorder.py             # 示范录制器
├── requirements.txt
└── README.md
```

## 快速开始

### 环境要求

- Python 3.9+
- Microsoft Edge 浏览器
- Windows（推荐）/ macOS / Linux

### 安装

```bash
# 克隆仓库
git clone https://github.com/YOUR_USERNAME/AISurf.git
cd AISurf

# 创建 conda 环境（推荐）
conda create -n surf python=3.10 -y
conda activate surf

# 安装依赖
pip install -r requirements.txt

# （可选）安装 Windows 加速包
pip install dxcam pydirectinput
```

### 训练

训练程序会自动启动 Edge 浏览器并管理窗口，无需手动操作。

```bash
# 方式一：直接 RL 训练（从零开始）
python main.py train

# 方式二：先预训练再 RL（推荐！需要先录制示范数据）
python main.py pretrain                    # 第1步：行为克隆预训练
python main.py train --model models/pretrained.pth  # 第2步：RL 微调

# 从 checkpoint 恢复
python main.py train --resume models/checkpoints/checkpoint_ep50.pth

# 指定训练轮数
python main.py train --model models/pretrained.pth --episodes 100
```

训练开始后，AI 将自动玩游戏并学习。建议每 10 轮查看一次输出，观察存活步数变化。

### 观看 AI 玩游戏

```bash
# 观看最佳模型
python main.py play

# 观看指定模型
python main.py play --model models/checkpoints/checkpoint_ep500.pth
```

### 示范录制（模仿学习）

录制你自己的游戏操作，用于预训练模型：

```bash
python demo_recorder.py
```

1. 打开 Edge → `edge://surf` → 进入经典模式
2. 启动录制器，选择 Edge 窗口
3. 用鼠标或键盘正常玩游戏
4. 按 **Ctrl+Q** 停止录制

录制的数据保存在 `demos/` 目录，可用于行为克隆预训练。

| 操作 | 功能 |
|---|---|
| 鼠标左右移动 | 控制方向 |
| 鼠标左键/右键 | 加速 |
| 方向键 / F 键 | 同样有效 |
| **Ctrl+P** | 暂停/恢复 |
| **Ctrl+Q** | 停止录制 |

### 可视化训练进度

```bash
# 绘制训练曲线（需要 matplotlib）
python main.py plot --save training_curves.png

# 打印文本摘要
python main.py plot --summary
```

## 工作原理

### 双数据源架构

```
截屏（mss）                    Selenium DOM
    │                              │
    ▼                              ▼
图像预处理                    读取游戏状态
(灰度+绿掩码+红掩码)          (分数/生命/加速/盾牌)
    │                              │
    ▼                              │
4帧堆叠 → 神经网络 → 动作选择      │
    │                              │
    ▼                              ▼
按键输入（pyautogui）        奖励计算 + Game Over 检测
```

### 状态表示

AI 通过截屏的 **三通道多光谱** 方案观察游戏：

| 通道 | 来源 | 用途 |
|---|---|---|
| 灰度图 | 单通道转换 | 空间感知、障碍物检测 |
| 绿色掩码 | HSV 颜色过滤 | 检测闪电和盾牌 |
| 红色掩码 | HSV 颜色过滤 | 检测红心和章鱼 |

每个通道缩放到 64×64 像素，并堆叠 4 帧以捕捉时序信息（运动）。神经网络的最终输入张量形状为 `(12, 64, 64)`。

### 神经网络架构

```
输入: 12 × 64 × 64
  ↓
Conv2d(12→32, 8×8, stride 4) + ReLU
  ↓
Conv2d(32→64, 4×4, stride 2) + ReLU
  ↓
Conv2d(64→64, 3×3, stride 1) + ReLU
  ↓
Flatten → 1024
  ↓
价值流: FC(1024→512) + ReLU → FC(512→1)
优势流: FC(1024→512) + ReLU → FC(512→5)
  ↓
Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
```

### 动作空间

| 索引 | 动作 | 按键 |
|---|---|---|
| 0 | 左移 | ← 方向键 |
| 1 | 右移 | → 方向键 |
| 2 | 减速 | ↑ 方向键 |
| 3 | 加速 | ↓ 方向键 |
| 4 | 使用闪电加速 | F 键 |

### 奖励设计（基于 DOM 精确计算）

| 事件 | 奖励 | 数据源 |
|---|---|---|
| 每步存活 | +1 | 帧计数 |
| 分数增长 | +0.01/分 | DOM 读取 |
| 撞障碍物（扣命） | -5 | DOM 生命变化 |
| 3 条命全没（Game Over） | -20 | DOM 生命=0 |

**不再猜测** — 所有奖励都基于 Selenium 从 DOM 读取的真实游戏状态。

### 最佳模型选择

最佳模型**不是**通过训练 loss 来选择的，而是通过**最近 20 轮的滚动平均存活步数**来评估。这个指标直接反映了 AI 的游戏表现。

## 训练日志

共 85 轮训练数据，分为三个阶段：

### 阶段一：原始训练（ep1-65）

行为克隆预训练后直接 RL 训练，表现波动较大但整体在提升。

| 指标 | 值 |
|---|---|
| 平均步数 | ~220 |
| 最佳单轮 | ep41: 474 步 |
| 说明 | 首次训练，探索为主 |

### 阶段二：Selenium 单例修复后（ep66-75）

修复了 Selenium 每轮重建导致的退化问题后，训练效果大幅提升。

| 指标 | 值 |
|---|---|
| 平均步数 | **473.0** |
| 最佳单轮 | ep72: **2000 步**（撞到最大步数上限！） |
| 退化次数 | 0 |

### 阶段三：继续训练（ep76-85）

| 指标 | 值 |
|---|---|
| 平均步数 | 265.9 |
| 最佳单轮 | ep76: 563 步 |
| 退化次数 | 0 |

### 可用模型

| 文件 | 说明 |
|---|---|
| `models/best_model.pth` | 🏆 最佳表现模型（ep70，滚动平均 473 步） |
| `models/final_model.pth` | 最终训练模型 |
| `models/pretrained.pth` | 行为克隆预训练（30 轮） |
| `models/checkpoints/` | 自动存档（每 50 轮保存一次） |

## 配置

所有参数可在 `config/settings.py` 中调整：

```python
# 训练超参数
learning_rate = 1e-4
gamma = 0.95
epsilon_decay_episodes = 500
batch_size = 128

# 颜色检测（HSV 范围）
green_hsv_lower = (35, 80, 80)
green_hsv_upper = (85, 255, 255)
```

## 技术说明

### Selenium 单例架构

Edge Surf 运行在 `chrome-untrusted://surf/` 安全沙箱 iframe 中，Selenium 的 `driver.get()` 多次调用后会退化（约 65 次后开始出现 1 步死问题）。

**解决方案**：Selenium 只在 `setup()` 时创建一次，全程复用：
- **按键** → pyautogui（快速可靠）
- **DOM 读取** → Selenium `execute_script()`（精确状态）
- **重启游戏** → pyautogui 按 F5 刷新 + 重新进入 iframe

这个方案彻底解决了训练退化问题，已验证 20+ 轮无退化。

### 为什么用 CPU 训练？

本项目针对 CPU 训练进行了优化。Intel U9 285H 提供了足够的性能来运行相对轻量的 DQN 架构。Selenium DOM 读取是主要瓶颈（~300ms/步），而不是神经网络推理。

### 训练结果

| 阶段 | 轮次 | 平均步数 | 说明 |
|---|---|---|---|
| 预训练（行为克隆） | 30 | - | Loss: 0.94 → 0.70 |
| RL 初期 | 1-65 | ~220 | 首次训练，探索为主 |
| RL 修复后 | 66-75 | **473** | 🏆 Selenium 单例修复，ep72 撞到 2000 步上限 |
| RL 继续 | 76-85 | 266 | 稳定训练，无退化 |

### 跨平台支持

| 平台 | 状态 | 说明 |
|---|---|---|
| Windows | ✅ 完整支持 | Selenium + mss 截屏 |
| macOS | 🟡 实验性 | 需要 Edge for Mac |
| Linux | 🟡 实验性 | Edge Linux 版有 Surf；需要 X11 |

## 已知问题

- **截屏延迟**：mss + Selenium DOM 读取导致每步约 100-200ms，训练速度受限于 Selenium 响应时间
- **颜色检测精度**：HSV 阈值可能需要根据显示器/分辨率调整
- **最大步数限制**：默认 2000 步/轮，可在 `config/settings.py` 的 `max_steps_per_episode` 中调整

## 致谢

- 灵感来自 [surfbot](https://github.com/qiufuyu123/surfbot)（作者: qiufuyu123）
- 基于 DeepMind DQN 论文和 Dueling DQN 架构

## 许可证

本项目采用 [PolyForm Noncommercial License 1.0.0](LICENSE) 许可。

**⚠️ 未经授权禁止用于比赛。**

---

<a name="english"></a>

# English

> AI Agent that learns to play the [Edge Surf](edge://surf) game using Deep Reinforcement Learning.

## Overview

AISurf uses a **Dueling DQN** architecture with a **dual data source** approach:
- **Screen capture (mss)** → neural network input (AI "sees" the game)
- **Selenium DOM** → precise game state (score/lives/boost/shield) for rewards and Game Over detection

### Key Features

- **Multi-channel state**: Grayscale (obstacles) + HSV color masks (items/enemies)
- **Selenium DOM reading**: Precise game state, no guessing
- **Dueling DQN**: More stable training than vanilla DQN
- **5 actions**: Left, Right, Up (slow), Down (speed), Boost (F key)
- **3-life system**: Collision costs a life but game continues
- **Auto-checkpointing**: Best model selected by rolling average survival steps

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/AISurf.git
cd AISurf
conda create -n surf python=3.10 -y && conda activate surf
pip install -r requirements.txt

# Pre-train with demo data
python main.py pretrain

# RL training (auto-starts Edge browser)
python main.py train --model models/pretrained.pth

# Specify episode count
python main.py train --model models/pretrained.pth --episodes 100

# Play
python main.py play

# Record demo (imitation learning)
python demo_recorder.py

# Plot
python main.py plot --save curves.png
```

## Known Issues

- **Screen capture latency**: mss + Selenium DOM reading causes ~100-200ms per step.
- **Color detection**: HSV thresholds may need adjustment for different displays/resolutions.

## License

Licensed under [PolyForm Noncommercial License 1.0.0](LICENSE). **Competition use prohibited without authorization.**
