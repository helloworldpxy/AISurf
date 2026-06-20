"""
屏幕截取模块。
使用 mss 实现跨平台截屏，可选用 dxcam 在 Windows 上加速。
"""
import numpy as np
import cv2
from typing import Optional, Dict
from config.settings import settings


class ScreenCapture:
    """从 Edge 浏览器窗口截取游戏帧。"""

    def __init__(self):
        self._backend = None
        self._sct = None
        self._camera = None
        self._monitor: Dict[str, int] = {}
        self._init_backend()

    def _init_backend(self):
        """尝试初始化最快的可用截屏后端。"""
        # 优先尝试 dxcam（仅 Windows，最快）
        try:
            import dxcam
            self._camera = dxcam.create(output_idx=0, output_color="BGR")
            self._backend = "dxcam"
            return
        except (ImportError, Exception):
            pass

        # 降级使用 mss（跨平台）
        try:
            import mss
            self._sct = mss.mss()
            self._backend = "mss"
            return
        except ImportError:
            raise RuntimeError("没有可用的截屏后端。请安装 'mss' 或 'dxcam'。")

    def set_window(self, left: int, top: int, width: int, height: int):
        """
        根据窗口位置设置截屏区域。
        Args:
            left: 窗口左边缘（距屏幕左侧的像素）
            top: 窗口顶部边缘（距屏幕顶部的像素）
            width: 窗口宽度
            height: 窗口高度
        """
        cfg = settings.window
        self._monitor = {
            "left": left,
            "top": top + cfg.crop_top,
            "width": width,
            "height": height - cfg.crop_top,
        }

    def grab(self) -> Optional[np.ndarray]:
        """
        从配置区域截取单帧。
        Returns:
            BGR numpy 数组，形状 (H, W, 3)，失败返回 None。
        """
        if not self._monitor:
            raise RuntimeError("请先调用 set_window() 再调用 grab()。")

        if self._backend == "dxcam":
            return self._grab_dxcam()
        else:
            return self._grab_mss()

    def _grab_mss(self) -> Optional[np.ndarray]:
        """使用 mss 截屏。"""
        try:
            screenshot = self._sct.grab(self._monitor)
            frame = np.array(screenshot)
            # mss 返回 BGRA 格式，去掉 alpha 通道
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            return frame
        except Exception:
            return None

    def _grab_dxcam(self) -> Optional[np.ndarray]:
        """使用 dxcam 截屏。"""
        try:
            region = (
                self._monitor["left"],
                self._monitor["top"],
                self._monitor["left"] + self._monitor["width"],
                self._monitor["top"] + self._monitor["height"],
            )
            frame = self._camera.grab(region=region)
            if frame is None:
                return None
            return frame.copy()
        except Exception:
            return None

    def close(self):
        """释放截屏资源。"""
        if self._sct is not None:
            self._sct.close()
            self._sct = None
        if self._camera is not None:
            del self._camera
            self._camera = None

    def __del__(self):
        self.close()
