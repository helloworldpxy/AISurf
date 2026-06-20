"""
输入控制模块。
负责向游戏发送键盘/鼠标操作。
"""
from config.settings import settings


class InputController:
    """向游戏窗口发送键盘操作。"""

    def __init__(self):
        self._backend = None
        self._pyautogui = None
        self._pydirectinput = None
        self._init_backend()
        self._action_map = self._build_action_map()

    def _init_backend(self):
        """初始化输入模拟后端。"""
        # 优先尝试 pydirectinput（Windows 下对游戏更可靠）
        try:
            import pydirectinput
            pydirectinput.FAILSAFE = False
            pydirectinput.PAUSE = 0.0
            self._pydirectinput = pydirectinput
            self._backend = "pydirectinput"
            return
        except ImportError:
            pass

        # 降级使用 pyautogui（跨平台）
        try:
            import pyautogui
            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0.0
            self._pyautogui = pyautogui
            self._backend = "pyautogui"
            return
        except ImportError:
            raise RuntimeError("没有可用的输入后端。请安装 'pyautogui' 或 'pydirectinput'。")

    def _build_action_map(self) -> dict:
        """从配置构建动作索引到按键名的映射。"""
        return dict(enumerate(settings.action.action_keys))

    def perform_action(self, action_index: int):
        """
        发送与动作索引对应的按键。
        Args:
            action_index: 0=左, 1=右, 2=上, 3=下, 4=闪电加速(F键)
        """
        key = self._action_map.get(action_index)
        if key is None:
            raise ValueError(f"无效的动作索引: {action_index}")

        if self._backend == "pydirectinput":
            self._pydirectinput.press(key)
        else:
            self._pyautogui.press(key)

    def press_key(self, key: str):
        """按下指定名称的任意按键。"""
        if self._backend == "pydirectinput":
            self._pydirectinput.press(key)
        else:
            self._pyautogui.press(key)

    def click(self, x: int, y: int):
        """在屏幕坐标处点击。"""
        if self._backend == "pydirectinput":
            self._pydirectinput.click(x, y)
        else:
            self._pyautogui.click(x, y)

    def press_space(self):
        """按空格键（开始/恢复游戏）。"""
        self.press_key("space")

    def press_f5(self):
        """按 F5 键（重新开始游戏）。"""
        self.press_key("f5")

    def get_action_name(self, action_index: int) -> str:
        """获取动作索引的人类可读名称。"""
        return settings.action.action_names[action_index]
