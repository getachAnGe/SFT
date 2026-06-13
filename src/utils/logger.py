"""
日志模块: 统一管理训练日志、评估日志、实验日志
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path


def setup_logger(
    name: str = "ecommerce_cs",
    log_dir: str = "./experiments/logs",
    level: int = logging.INFO
) -> logging.Logger:
    """创建统一日志器, 同时输出到文件和控制台"""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_fmt)

    # 文件输出
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(log_dir, f"{name}_{timestamp}.log")
    file_handler = logging.FileHandler(file_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.info(f"日志文件: {file_path}")
    return logger


def get_experiment_logger(exp_name: str, log_dir: str = "./experiments/logs") -> logging.Logger:
    """为单个实验创建独立日志器"""
    return setup_logger(name=f"exp_{exp_name}", log_dir=log_dir)