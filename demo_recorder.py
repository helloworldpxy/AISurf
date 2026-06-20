"""
示范录制器。
录制玩家的游戏操作（截屏 + 鼠标/键盘），保存为训练数据。

用法:
    conda activate surf
    python demo_recorder.py

操作:
    - 鼠标控制: 移动鼠标左右控制方向，左键/右键加速
    - 键盘控制: 方向键 + F 键
    - Ctrl+Q: 停止录制
    - Ctrl+P: 暂停/恢复
"""
import os
import sys
import time
import json
import ctypes
import numpy as np
import cv2
import threading
from datetime import datetime

from config.settings import settings
from core.capture import ScreenCapture
from core.preprocessor import FramePreprocessor


class DemoRecorder:
    """录制玩家操作的示范数据（支持鼠标 + 键盘）。"""

    def __init__(self, output_dir: str = "demos"):
        self.output_dir = output_dir
        self.session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(output_dir, self.session_name)
        self.frames_dir = os.path.join(self.session_dir, "frames")
        self.labels_path = os.path.join(self.session_dir, "labels.json")

        self.capture = ScreenCapture()
        self.preprocessor = FramePreprocessor()

        self.recording = False
        self.paused = False

        # 操作日志: [(timestamp, action_idx, source), ...]
        # action: 0=左, 1=右, 2=上, 3=下, 4=闪电, 5=直行(无操作)
        self.action_log: list = []
        self.frame_count = 0

        # 游戏窗口信息
        self.win_left: int = 0
        self.win_top: int = 0
        self.win_width: int = 0
        self.win_height: int = 0
        self.win_center_x: int = 0

        # 鼠标灵敏度：偏移超过窗口宽度的此比例才触发左右
        self._mouse_sensitivity: float = 0.10

    def setup(self):
        """交互式设置窗口。"""
        try:
            import pygetwindow as gw
        except ImportError:
            print("需要 pygetwindow。请安装: pip install pygetwindow")
            sys.exit(1)

        all_titles = gw.getAllTitles()
        valid_windows = [(i, t) for i, t in enumerate(all_titles) if t.strip()]

        print("\n=== AISurf 示范录制器 ===")
        print("可用窗口:")
        for idx, title in valid_windows:
            print(f"  {idx + 1}. {title}")

        while True:
            try:
                choice = int(input("\n请输入 Edge 浏览器窗口的编号: "))
                if 1 <= choice <= len(all_titles):
                    break
                print("无效编号，请重试。")
            except ValueError:
                print("请输入数字。")

        selected_title = all_titles[choice - 1]
        windows = gw.getWindowsWithTitle(selected_title)
        if not windows:
            print(f"未找到窗口: {selected_title}")
            sys.exit(1)

        window = windows[0]
        cfg = settings.window
        window.resizeTo(cfg.desired_width, cfg.desired_height)
        time.sleep(0.5)

        self.win_left = window.left
        self.win_top = window.top
        self.win_width = window.width
        self.win_height = window.height
        self.win_center_x = self.win_left + self.win_width // 2

        self.capture.set_window(
            left=self.win_left,
            top=self.win_top,
            width=self.win_width,
            height=self.win_height,
        )

        os.makedirs(self.frames_dir, exist_ok=True)

        print(f"\n[录制器] 窗口已配置: {selected_title}")
        print(f"[录制器] 数据将保存到: {self.session_dir}")
        return window

    def start(self):
        """开始录制。"""
        window = self.setup()
        self.recording = True

        # 启动键盘监听线程
        kb_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
        kb_thread.start()

        # 启动截屏+鼠标采样线程
        capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        capture_thread.start()

        print(f"\n{'='*50}")
        print(f"  录制已启动！")
        print(f"  鼠标控制: 移动鼠标左右 + 左键/右键加速")
        print(f"  键盘控制: 方向键 + F 键")
        print(f"  Ctrl+P: 暂停/恢复")
        print(f"  Ctrl+Q: 停止录制")
        print(f"{'='*50}\n")

        try:
            while self.recording:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        """停止录制并保存数据。"""
        self.recording = False
        time.sleep(0.5)
        self._save_labels()
        print(f"\n[录制器] 录制已停止。")
        print(f"[录制器] 共录制 {self.frame_count} 帧")
        print(f"[录制器] 数据保存在: {self.session_dir}")

    def _keyboard_listener(self):
        """监听键盘输入。"""
        try:
            import keyboard
        except ImportError:
            print("[录制器] 未安装 keyboard 库，仅使用鼠标控制。")
            return

        keyboard.add_hotkey("ctrl+q", lambda: setattr(self, 'recording', False))
        keyboard.add_hotkey("ctrl+p", lambda: setattr(self, 'paused', not self.paused))

        key_map = {"left": 0, "right": 1, "up": 2, "down": 3, "f": 4}

        def on_key(event):
            if not self.recording or self.paused:
                return
            action = key_map.get(event.name, -1)
            if action >= 0:
                self.action_log.append({
                    "time": time.time(),
                    "action": action,
                    "frame": self.frame_count,
                    "src": "keyboard",
                })

        keyboard.on_press(on_key)

        while self.recording:
            time.sleep(0.1)

    def _capture_loop(self):
        """持续截屏 + 鼠标位置采样循环。"""
        import pyautogui
        pyautogui.FAILSAFE = False  # 录制器只读取鼠标位置，不需要安全限制

        frame_interval = 1.0 / settings.frame_rate

        while self.recording:
            if self.paused:
                time.sleep(0.1)
                continue

            # 截屏
            frame = self.capture.grab()
            if frame is None:
                time.sleep(frame_interval)
                continue

            # 处理帧
            state, score_region = self.preprocessor.process(frame)

            # 采样鼠标位置
            mouse_x, _ = pyautogui.position()
            dx = mouse_x - self.win_center_x
            threshold = self.win_width * self._mouse_sensitivity

            # 检测鼠标按键状态（通过 Windows API 读取，不会干扰游戏）
            # VK_LBUTTON=0x01, VK_RBUTTON=0x02, 高位为1表示按下
            left_pressed = ctypes.windll.user32.GetKeyState(0x01) & 0x8000
            right_pressed = ctypes.windll.user32.GetKeyState(0x02) & 0x8000
            if left_pressed or right_pressed:
                mouse_action = 4  # 闪电/加速
            elif dx < -threshold:
                mouse_action = 0  # 左
            elif dx > threshold:
                mouse_action = 1  # 右
            else:
                mouse_action = 5  # 直行

            # 记录动作（与帧同步）
            self.action_log.append({
                "time": time.time(),
                "action": mouse_action,
                "frame": self.frame_count,
                "src": "mouse",
            })

            # 保存帧图像（BGR格式：B=灰度, G=绿掩码, R=红掩码）
            frame_path = os.path.join(self.frames_dir, f"frame_{self.frame_count:06d}.png")
            gray = state[0].astype(np.uint8)
            green = state[1].astype(np.uint8)
            red = state[2].astype(np.uint8)
            combined = np.stack([gray, green, red], axis=-1)  # BGR: B=灰度, G=绿, R=红
            cv2.imwrite(frame_path, combined)

            self.frame_count += 1
            time.sleep(frame_interval)

    def _save_labels(self):
        """保存录制标签数据。"""
        labels = {
            "session": self.session_name,
            "total_frames": self.frame_count,
            "frame_rate": settings.frame_rate,
            "frame_size": list(settings.preprocessing.frame_size),
            "actions": self.action_log,
        }

        with open(self.labels_path, "w", encoding="utf-8") as f:
            json.dump(labels, f, indent=2, ensure_ascii=False)

        print(f"[录制器] 标签已保存: {self.labels_path}")


if __name__ == "__main__":
    recorder = DemoRecorder()
    recorder.start()
