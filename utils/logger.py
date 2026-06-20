"""
日志工具模块。
提供训练进度的结构化日志记录。
"""
import logging
import os
import sys
from datetime import datetime
from config.settings import settings


def setup_logger(name: str = "aisurf", level: int = logging.INFO) -> logging.Logger:
    """
    设置同时具有控制台和文件处理器的日志记录器。
    Args:
        name: 日志记录器名称。
        level: 日志级别。
    Returns:
        配置好的日志记录器实例。
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免添加重复的处理器
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器
    try:
        log_dir = settings.paths.logs_dir
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"train_{timestamp}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.warning(f"Could not create log file: {e}")

    return logger
