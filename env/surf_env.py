"""
Edge Surf 游戏环境。
整合截屏、DOM 读取、图像预处理和输入控制。

关键设计：
- Selenium 只建一次，全程复用，永不重建
- 按键走 pyautogui（快速可靠）
- Selenium 只负责读 DOM（lives / score / boost / shield）
- 重启游戏用 pyautogui 按 F5（不用 driver.get()）
"""
import time
import numpy as np
from typing import Tuple, Dict, Any, Optional

from config.settings import settings
from core.capture import ScreenCapture
from core.preprocessor import FramePreprocessor
from core.game_state import GameStateReader
from core.game_detector import GameDetector
from core.input_controller import InputController


class SurfEnv:
    """Edge Surf 游戏的 Gym 风格环境。"""

    def __init__(self):
        self._state_reader: Optional[GameStateReader] = None
        self._capture: Optional[ScreenCapture] = None
        self._preprocessor: Optional[FramePreprocessor] = None
        self._detector: Optional[GameDetector] = None
        self._input: Optional[InputController] = None
        self._step_delay: float = 1.0 / 30.0  # ~30fps
        self._initialized: bool = False

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def setup(self):
        """
        一次性初始化所有组件。
        Selenium 只在这里创建一次，后续永不重建。
        """
        if self._initialized:
            return

        print("[SurfEnv] 初始化中...")

        # 1. Selenium —— 只建一次！
        self._state_reader = GameStateReader()
        if not self._state_reader.connect():
            raise RuntimeError("Selenium 连接失败！请确保 Edge 浏览器已安装。")

        # 2. 获取 Edge 窗口位置 / 大小
        driver = self._state_reader._driver
        try:
            pos = driver.get_window_position()
            size = driver.get_window_size()
            left, top = pos["x"], pos["y"]
            width, height = size["width"], size["height"]
        except Exception:
            left, top = 10, 10
            width = settings.window.desired_width
            height = settings.window.desired_height

        print(f"[SurfEnv] 窗口: ({left}, {top}), {width}x{height}")

        # 3. 截屏
        self._capture = ScreenCapture()
        self._capture.set_window(left, top, width, height)

        # 4. 其余组件
        self._preprocessor = FramePreprocessor()
        self._detector = GameDetector()
        self._input = InputController()

        self._initialized = True
        print("[SurfEnv] 初始化完成！")

    def reset(self) -> np.ndarray:
        """
        重启游戏并返回初始状态。
        使用 pyautogui 按 F5 刷新页面（不用 driver.get()）。
        Returns:
            初始状态，形状 (12, 64, 64)
        """
        # 1. F5 刷新
        self._input.press_f5()
        time.sleep(4)

        # 2. 重新进入 iframe（F5 后 iframe 上下文丢失）
        self._re_enter_iframe()

        # 3. 重置内部状态
        self._state_reader.reset_state()
        self._preprocessor.reset()
        self._detector.reset()

        # 4. 按空格开始游戏
        self._input.press_space()
        time.sleep(2)

        # 5. 如果没启动，再试一次
        dom = self._state_reader.read_state()
        if dom["score"] == 0:
            self._input.press_space()
            time.sleep(2)

        # 6. 截取第一帧
        frame = self._capture.grab()
        if frame is None:
            return np.zeros((12, 64, 64), dtype=np.float32)

        state, _ = self._preprocessor.process(frame)
        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行一步动作。
        Args:
            action: 动作索引 (0=左, 1=右, 2=减速, 3=加速, 4=闪电)
        Returns:
            (state, reward, done, info)
        """
        # 1. 发送按键（pyautogui，快速可靠）
        self._input.perform_action(action)

        # 2. 等一帧
        time.sleep(self._step_delay)

        # 3. 截屏
        frame = self._capture.grab()
        if frame is None:
            z = np.zeros((12, 64, 64), dtype=np.float32)
            return z, -20.0, True, {"game_over": True, "death": True, "score": 0, "lives": 0}

        # 4. 读 DOM 状态（Selenium，精确）
        dom = self._state_reader.read_state()

        # 5. 预处理帧
        state, _ = self._preprocessor.process(frame)

        # 6. 死亡检测（屏幕震动）
        death = self._detector.detect_death(frame)

        # 7. 计算奖励
        reward, done, info = self._compute_reward(dom, death)

        return state, reward, done, info

    def close(self):
        """清理所有资源。"""
        if self._state_reader:
            self._state_reader.disconnect()
        if self._capture:
            self._capture.close()
        print("[SurfEnv] 已关闭。")

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _compute_reward(
        self, dom: Dict[str, Any], death_detected: bool
    ) -> Tuple[float, bool, Dict[str, Any]]:
        """根据 DOM 状态和视觉检测计算奖励。"""
        cfg = settings.training
        reward = cfg.reward_alive  # +1.0 存活奖励
        done = False
        info: Dict[str, Any] = {
            "death": False,
            "game_over": False,
            "score": dom.get("score", 0),
            "lives": dom.get("lives", 3),
        }

        # 分数增长奖励
        score_delta = dom.get("score_delta", 0)
        if score_delta > 0:
            reward += score_delta * 0.01

        # 生命变化
        lives = dom.get("lives", 3)
        lives_lost = dom.get("lives_lost", False)

        if lives <= 0:
            # Game Over — 3 条命全没了
            reward += cfg.reward_octopus_catch  # -20
            done = True
            info["game_over"] = True
            info["death"] = True
        elif lives_lost or death_detected:
            # 撞障碍物，丢一条命
            reward += cfg.reward_obstacle_hit  # -5
            info["death"] = True

        return reward, done, info

    def _re_enter_iframe(self):
        """F5 刷新后重新进入游戏 iframe。"""
        driver = self._state_reader._driver
        if driver is None:
            return

        # 先退出当前 iframe 上下文
        try:
            driver.switch_to.default_content()
            self._state_reader._in_iframe = False
        except Exception:
            pass

        # 重试进入 iframe（页面可能还在加载）
        for attempt in range(6):
            try:
                time.sleep(1)
                iframes = driver.find_elements("tag name", "iframe")
                if iframes:
                    driver.switch_to.frame(iframes[0])
                    self._state_reader._in_iframe = True
                    return
            except Exception:
                continue

        print("[SurfEnv] ⚠ 警告：未能重新进入 iframe！DOM 读取可能失败。")

    def __del__(self):
        self.close()
