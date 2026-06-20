"""
游戏状态读取模块。
通过 Selenium 连接 Edge 浏览器，从 DOM 读取精确的游戏状态。

读取的状态：
- score: 当前分数（距离）
- lives_full / lives_empty: 生命数量
- boost_full / boost_empty: 加速槽数量
- shield: 盾牌数量
- is_game_over: 是否 Game Over
"""
import time
from typing import Optional, Dict, Any

from config.settings import settings


class GameStateReader:
    """通过 Selenium 读取 Edge Surf 游戏的 DOM 状态。"""

    def __init__(self):
        self._driver = None
        self._in_iframe = False
        self._last_state: Optional[Dict[str, Any]] = None

    def connect(self) -> bool:
        """
        连接到 Edge 浏览器并进入游戏 iframe。
        Returns:
            连接是否成功。
        """
        try:
            from selenium import webdriver
            from selenium.webdriver.edge.options import Options
            from selenium.webdriver.edge.service import Service
            from webdriver_manager.microsoft import EdgeChromiumDriverManager

            options = Options()
            options.add_argument("--start-maximized")
            options.add_experimental_option("excludeSwitches", ["enable-logging"])

            service = Service(EdgeChromiumDriverManager().install())
            self._driver = webdriver.Edge(service=service, options=options)

            # 设置固定窗口大小（与 settings 一致）
            self._driver.set_window_size(
                settings.window.desired_width,
                settings.window.desired_height
            )
            time.sleep(1)

            # 导航到 Surf 游戏
            self._driver.get("edge://surf")
            time.sleep(5)

            # 进入 iframe
            iframes = self._driver.find_elements("tag name", "iframe")
            if iframes:
                self._driver.switch_to.frame(iframes[0])
                self._in_iframe = True

            print("[GameState] Selenium 连接成功")
            return True

        except Exception as e:
            print(f"[GameState] Selenium 连接失败: {e}")
            self._driver = None
            return False

    def disconnect(self):
        """断开 Selenium 连接。"""
        if self._driver:
            try:
                if self._in_iframe:
                    self._driver.switch_to.default_content()
                self._driver.quit()
            except Exception:
                pass
            self._driver = None
            self._in_iframe = False

    def press_key(self, key: str):
        """通过 Selenium 发送按键。"""
        if not self._driver:
            return
        try:
            from selenium.webdriver.common.keys import Keys
            key_map = {
                "left": Keys.LEFT,
                "right": Keys.RIGHT,
                "up": Keys.UP,
                "down": Keys.DOWN,
                "f": "f",
                "space": Keys.SPACE,
            }
            selenium_key = key_map.get(key, key)
            body = self._driver.find_element("tag name", "body")
            body.send_keys(selenium_key)
        except Exception:
            pass

    def read_state(self) -> Dict[str, Any]:
        """
        从 DOM 读取当前游戏状态。
        Returns:
            包含以下键的字典:
            - score: int (当前分数)
            - lives: int (剩余生命数)
            - boost: int (当前加速槽数)
            - shield: int (盾牌数)
            - prev_score: int (上一次的分数，用于计算分数变化)
            - score_delta: int (分数变化量)
            - lives_lost: bool (本次是否丢了命)
            - is_game_over: bool (是否 Game Over)
        """
        if not self._driver:
            return self._default_state()

        try:
            raw = self._driver.execute_script("""
                var r = {};
                var scoreEl = document.querySelector('.stats-score');
                r.score = scoreEl ? parseInt(scoreEl.textContent) || 0 : 0;
                r.lifeFull = document.querySelectorAll('.life-full').length;
                r.lifeEmpty = document.querySelectorAll('.life-empty').length;
                r.boostFull = document.querySelectorAll('.boost-full').length;
                r.boostEmpty = document.querySelectorAll('.boost-empty').length;
                r.shield = document.querySelectorAll('.shield:not(.empty)').length;
                return r;
            """)

            score = raw.get("score", 0)
            lives = raw.get("lifeFull", 3)
            boost = raw.get("boostFull", 0)
            shield = raw.get("shield", 0)

            # 计算与上次的状态差异
            prev_score = 0
            prev_lives = 3
            if self._last_state:
                prev_score = self._last_state.get("score", 0)
                prev_lives = self._last_state.get("lives", 3)

            score_delta = score - prev_score
            lives_lost = lives < prev_lives
            is_game_over = lives <= 0

            state = {
                "score": score,
                "lives": lives,
                "boost": boost,
                "shield": shield,
                "prev_score": prev_score,
                "score_delta": score_delta,
                "lives_lost": lives_lost,
                "is_game_over": is_game_over,
            }

            self._last_state = state.copy()
            return state

        except Exception as e:
            return self._default_state()

    def reset_state(self):
        """重置状态跟踪（新游戏开始时调用）。"""
        self._last_state = None

    def start_game(self):
        """开始游戏。先尝试点击重玩按钮，再按空格。"""
        # 尝试点击游戏结束屏幕上的重玩按钮（可见的无文字 btn）
        try:
            buttons = self._driver.find_elements("css selector", "button.btn")
            for btn in buttons:
                if btn.is_displayed() and btn.text.strip() == "":
                    btn.click()
                    time.sleep(1)
                    break
        except Exception:
            pass

        self.press_key("space")
        time.sleep(2)
        # 验证游戏是否开始（分数应该 > 0）
        state = self.read_state()
        if state["score"] == 0:
            # 可能没启动，再试一次
            self.press_key("space")
            time.sleep(2)

    def verify_game_running(self) -> bool:
        """验证游戏是否在运行（分数是否在增长）。"""
        state1 = self.read_state()
        time.sleep(0.5)
        state2 = self.read_state()
        return state2["score"] > state1["score"]

    def refresh_page(self):
        """重新导航到游戏页面（比 refresh 更可靠）。"""
        if self._driver:
            try:
                # 先退出 iframe
                if self._in_iframe:
                    self._driver.switch_to.default_content()
                    self._in_iframe = False
                # 重新导航（比 refresh 更可靠）
                self._driver.get("edge://surf")
                time.sleep(5)
                # 重新进入 iframe
                iframes = self._driver.find_elements("tag name", "iframe")
                if iframes:
                    self._driver.switch_to.frame(iframes[0])
                    self._in_iframe = True
            except Exception as e:
                print(f"[GameState] 刷新失败: {e}")
                # 最后手段：尝试直接导航
                try:
                    self._driver.get("edge://surf")
                    time.sleep(5)
                    iframes = self._driver.find_elements("tag name", "iframe")
                    if iframes:
                        self._driver.switch_to.frame(iframes[0])
                        self._in_iframe = True
                except Exception:
                    pass

    @property
    def is_connected(self) -> bool:
        return self._driver is not None

    @staticmethod
    def _default_state() -> Dict[str, Any]:
        return {
            "score": 0, "lives": 3, "boost": 0, "shield": 0,
            "prev_score": 0, "score_delta": 0,
            "lives_lost": False, "is_game_over": False,
        }
