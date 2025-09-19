"""
日志配置模块
提供统一的日志配置和记录功能
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from config import config


class ColoredFormatter(logging.Formatter):
    """
    带颜色的日志格式化器
    ====================
    
    为控制台输出的日志添加颜色，提高日志的可读性。
    不同级别的日志消息使用不同的颜色显示：
    - DEBUG: 青色 - 调试信息
    - INFO: 绿色 - 一般信息  
    - WARNING: 黄色 - 警告信息
    - ERROR: 红色 - 错误信息
    - CRITICAL: 紫色 - 严重错误
    
    这个格式化器只影响控制台输出，文件输出保持原始格式。
    """
    
    # ANSI颜色代码定义
    COLORS = {
        'DEBUG': '\033[36m',     # 青色 - 调试信息
        'INFO': '\033[32m',      # 绿色 - 正常信息
        'WARNING': '\033[33m',   # 黄色 - 警告信息
        'ERROR': '\033[31m',     # 红色 - 错误信息
        'CRITICAL': '\033[35m',  # 紫色 - 严重错误
        'RESET': '\033[0m'       # 重置颜色
    }
    
    def format(self, record):
        """
        格式化日志记录，为不同级别添加相应颜色
        
        Args:
            record: 日志记录对象
            
        Returns:
            格式化后的彩色日志字符串
        """
        # 为日志级别添加颜色代码
        if record.levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[record.levelname]}"
                f"{record.levelname}"
                f"{self.COLORS['RESET']}"
            )
        
        return super().format(record)


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: str = None,
    format_str: str = None,
    console_output: bool = True,
    file_output: bool = True,
    colored: bool = True
) -> logging.Logger:
    """
    日志记录器设置函数
    ==================
    
    创建和配置一个完整的日志记录器，支持控制台和文件双重输出。
    这是项目日志系统的核心函数，为整个项目提供统一的日志记录功能。
    
    功能特性：
    - 双重输出：同时输出到控制台和文件
    - 颜色支持：控制台输出支持颜色区分日志级别
    - 灵活配置：支持自定义日志格式、级别、输出方式
    - 自动创建：自动创建日志文件目录
    - 重复避免：避免重复添加处理器
    
    应用场景：
    - 训练过程日志记录
    - 数据处理进度追踪
    - 错误信息记录和调试
    - 实验结果记录
    
    Args:
        name: 日志记录器名称，通常使用模块名 (__name__)
        log_file: 日志文件路径，如果为None则不输出到文件
        level: 日志级别
        format_str: 日志格式字符串
        console_output: 是否输出到控制台
        file_output: 是否输出到文件
        colored: 控制台输出是否使用颜色
    
    Returns:
        配置好的日志记录器
    """
    # 设置默认值
    if level is None:
        level = config.LOG_LEVEL
    if format_str is None:
        format_str = config.LOG_FORMAT
    
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 创建格式化器
    formatter = logging.Formatter(format_str)
    colored_formatter = ColoredFormatter(format_str) if colored else formatter
    
    # 控制台处理器
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper()))
        console_handler.setFormatter(colored_formatter)
        logger.addHandler(console_handler)
    
    # 文件处理器
    if file_output and log_file:
        # 确保日志目录存在
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # 防止日志传播到父记录器
    logger.propagate = False
    
    return logger


def get_logger(name: str, **kwargs) -> logging.Logger:
    """
    获取日志记录器（简化接口）
    
    Args:
        name: 日志记录器名称
        **kwargs: 其他配置参数
    
    Returns:
        日志记录器
    """
    # 默认日志文件路径
    if 'log_file' not in kwargs:
        log_dir = config.LOG_DIR
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # 使用模块名作为日志文件名
        module_name = name.split('.')[-1] if '.' in name else name
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = log_dir / f"{module_name}_{timestamp}.log"
        kwargs['log_file'] = str(log_file)
    
    return setup_logger(name, **kwargs)


class ExperimentLogger:
    """实验日志记录器"""
    
    def __init__(self, experiment_dir: Path, experiment_name: str = None):
        self.experiment_dir = Path(experiment_dir)
        self.experiment_name = experiment_name or self.experiment_dir.name
        
        # 创建实验日志目录
        self.log_dir = self.experiment_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志文件
        self.train_log_file = self.log_dir / "train.log"
        self.eval_log_file = self.log_dir / "eval.log"
        self.general_log_file = self.log_dir / "general.log"
        
        # 创建日志记录器
        self.train_logger = setup_logger(
            f"{self.experiment_name}.train",
            log_file=str(self.train_log_file),
            console_output=True,
            file_output=True
        )
        
        self.eval_logger = setup_logger(
            f"{self.experiment_name}.eval",
            log_file=str(self.eval_log_file),
            console_output=True,
            file_output=True
        )
        
        self.general_logger = setup_logger(
            f"{self.experiment_name}.general",
            log_file=str(self.general_log_file),
            console_output=True,
            file_output=True
        )
    
    def log_config(self, config_dict: Dict[str, Any]):
        """记录配置信息"""
        self.general_logger.info("=" * 50)
        self.general_logger.info(f"实验开始: {self.experiment_name}")
        self.general_logger.info("=" * 50)
        
        self.general_logger.info("配置信息:")
        for key, value in config_dict.items():
            self.general_logger.info(f"  {key}: {value}")
        
        self.general_logger.info("=" * 50)
    
    def log_train_step(self, epoch: int, step: int, loss: float, lr: float = None, **metrics):
        """记录训练步骤"""
        msg = f"Epoch {epoch}, Step {step}, Loss: {loss:.4f}"
        if lr is not None:
            msg += f", LR: {lr:.6f}"
        
        for metric_name, metric_value in metrics.items():
            msg += f", {metric_name}: {metric_value:.4f}"
        
        self.train_logger.info(msg)
    
    def log_eval_results(self, epoch: int, results: Dict[str, float], split: str = "val"):
        """记录评估结果"""
        self.eval_logger.info(f"Epoch {epoch} {split.upper()} Results:")
        for metric_name, metric_value in results.items():
            self.eval_logger.info(f"  {metric_name}: {metric_value:.4f}")
    
    def log_best_model(self, epoch: int, metric: str, value: float):
        """记录最佳模型信息"""
        self.general_logger.info(f"新的最佳模型 - Epoch {epoch}, {metric}: {value:.4f}")
    
    def log_experiment_end(self, total_time: float, best_results: Dict[str, float] = None):
        """记录实验结束信息"""
        self.general_logger.info("=" * 50)
        self.general_logger.info(f"实验结束: {self.experiment_name}")
        self.general_logger.info(f"总用时: {total_time:.2f} 秒")
        
        if best_results:
            self.general_logger.info("最佳结果:")
            for metric_name, metric_value in best_results.items():
                self.general_logger.info(f"  {metric_name}: {metric_value:.4f}")
        
        self.general_logger.info("=" * 50)


class MetricsLogger:
    """指标记录器"""
    
    def __init__(self, log_file: Path):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 创建CSV头部
        if not self.log_file.exists():
            with open(self.log_file, 'w', encoding='utf-8') as f:
                f.write("timestamp,epoch,step,split,metric,value\n")
    
    def log_metric(self, epoch: int, step: int, split: str, metric: str, value: float):
        """记录指标"""
        timestamp = datetime.now().isoformat()
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(f"{timestamp},{epoch},{step},{split},{metric},{value}\n")
    
    def log_metrics(self, epoch: int, step: int, split: str, metrics: Dict[str, float]):
        """批量记录指标"""
        for metric, value in metrics.items():
            self.log_metric(epoch, step, split, metric, value)


def test_logger():
    """测试日志功能"""
    # 测试基础日志记录器
    logger = get_logger(__name__)
    
    logger.debug("这是一个调试消息")
    logger.info("这是一个信息消息")
    logger.warning("这是一个警告消息")
    logger.error("这是一个错误消息")
    logger.critical("这是一个严重错误消息")
    
    # 测试实验日志记录器
    exp_dir = config.EXPERIMENTS_DIR / "test_experiment"
    exp_logger = ExperimentLogger(exp_dir, "test")
    
    # 记录配置
    test_config = {
        "model": "bert",
        "batch_size": 32,
        "learning_rate": 2e-5
    }
    exp_logger.log_config(test_config)
    
    # 记录训练步骤
    exp_logger.log_train_step(1, 100, 0.5, 2e-5, accuracy=0.85)
    
    # 记录评估结果
    eval_results = {"accuracy": 0.88, "f1": 0.87}
    exp_logger.log_eval_results(1, eval_results)
    
    # 记录最佳模型
    exp_logger.log_best_model(1, "f1", 0.87)
    
    # 记录实验结束
    exp_logger.log_experiment_end(3600, eval_results)
    
    print("日志测试完成")


if __name__ == "__main__":
    test_logger()