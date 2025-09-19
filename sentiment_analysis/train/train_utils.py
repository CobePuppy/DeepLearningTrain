"""
训练工具模块
包含早停机制、学习率调度、训练日志保存等工具
"""

import os
import math
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

from config import config
from utils.logger import get_logger
from utils.path_utils import ensure_dir

logger = get_logger(__name__)


class EarlyStopping:
    """早停机制"""
    
    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 0.001,
        monitor: str = 'val_f1',
        mode: str = 'max',
        restore_best_weights: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
        if mode == 'max':
            self.monitor_op = np.greater
            self.min_delta *= 1
        else:
            self.monitor_op = np.less
            self.min_delta *= -1
    
    def __call__(self, current_score: float, model: nn.Module = None) -> bool:
        """
        检查是否应该早停
        
        Args:
            current_score: 当前指标值
            model: 模型（用于保存最佳权重）
        
        Returns:
            是否早停
        """
        if self.best_score is None:
            self.best_score = current_score
            if model is not None and self.restore_best_weights:
                self.best_weights = model.state_dict().copy() if hasattr(model.state_dict(), 'copy') else {k: v.clone() for k, v in model.state_dict().items()}
        elif self.monitor_op(current_score, self.best_score + self.min_delta):
            self.best_score = current_score
            self.counter = 0
            if model is not None and self.restore_best_weights:
                self.best_weights = model.state_dict().copy() if hasattr(model.state_dict(), 'copy') else {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
        
        if self.counter >= self.patience:
            if model is not None and self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
                logger.info("恢复最佳权重")
            return True
        
        return False


class AverageMeter:
    """平均指标计算器"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CosineAnnealingWarmRestartsWithWarmup(_LRScheduler):
    """带预热的余弦退火重启学习率调度器"""
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        T_0: int,
        T_mult: int = 1,
        eta_min: float = 0,
        warmup_steps: int = 0,
        warmup_lr: float = 1e-7,
        last_epoch: int = -1
    ):
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_steps = warmup_steps
        self.warmup_lr = warmup_lr
        self.T_cur = 0
        self.T_i = T_0
        
        super(CosineAnnealingWarmRestartsWithWarmup, self).__init__(optimizer, last_epoch)
    
    def restart(self):
        self.T_cur = 0
        self.T_i = self.T_i * self.T_mult
    
    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # 预热阶段
            return [self.warmup_lr + (base_lr - self.warmup_lr) * self.last_epoch / self.warmup_steps
                    for base_lr in self.base_lrs]
        else:
            # 余弦退火阶段
            return [self.eta_min + (base_lr - self.eta_min) * 
                    (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
                    for base_lr in self.base_lrs]
    
    def step(self, epoch: int = None):
        if epoch is None:
            epoch = self.last_epoch + 1
        
        self.last_epoch = epoch
        
        if epoch >= self.warmup_steps:
            self.T_cur += 1
            if self.T_cur >= self.T_i:
                self.restart()
        
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


def create_optimizer(model: nn.Module, optimizer_name: str = None, **kwargs) -> optim.Optimizer:
    """
    创建优化器
    
    Args:
        model: 模型
        optimizer_name: 优化器名称
        **kwargs: 优化器参数
    
    Returns:
        优化器
    """
    if optimizer_name is None:
        optimizer_name = config.OPTIMIZER.lower()
    
    # 获取模型参数
    parameters = model.parameters()
    
    # 设置默认参数
    lr = kwargs.get('lr', config.LEARNING_RATE)
    weight_decay = kwargs.get('weight_decay', config.WEIGHT_DECAY)
    
    if optimizer_name == 'adamw':
        optimizer = optim.AdamW(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=kwargs.get('betas', (0.9, 0.999)),
            eps=kwargs.get('eps', 1e-8)
        )
    elif optimizer_name == 'adam':
        optimizer = optim.Adam(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=kwargs.get('betas', (0.9, 0.999)),
            eps=kwargs.get('eps', 1e-8)
        )
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            momentum=kwargs.get('momentum', 0.9),
            nesterov=kwargs.get('nesterov', False)
        )
    elif optimizer_name == 'rmsprop':
        optimizer = optim.RMSprop(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            momentum=kwargs.get('momentum', 0),
            alpha=kwargs.get('alpha', 0.99)
        )
    else:
        raise ValueError(f"不支持的优化器: {optimizer_name}")
    
    logger.info(f"创建优化器: {optimizer_name}, lr={lr}, weight_decay={weight_decay}")
    return optimizer


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = None,
    num_training_steps: int = None,
    **kwargs
) -> Optional[_LRScheduler]:
    """
    创建学习率调度器
    
    Args:
        optimizer: 优化器
        scheduler_name: 调度器名称
        num_training_steps: 总训练步数
        **kwargs: 调度器参数
    
    Returns:
        学习率调度器
    """
    if scheduler_name is None:
        scheduler_name = config.SCHEDULER.lower()
    
    if scheduler_name == 'none' or scheduler_name is None:
        return None
    
    if scheduler_name == 'linear':
        from transformers import get_linear_schedule_with_warmup
        
        num_warmup_steps = kwargs.get('num_warmup_steps', config.WARMUP_STEPS)
        if num_training_steps is None:
            num_training_steps = kwargs.get('num_training_steps', 10000)
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    
    elif scheduler_name == 'cosine':
        from transformers import get_cosine_schedule_with_warmup
        
        num_warmup_steps = kwargs.get('num_warmup_steps', config.WARMUP_STEPS)
        if num_training_steps is None:
            num_training_steps = kwargs.get('num_training_steps', 10000)
        
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    
    elif scheduler_name == 'cosine_restarts':
        T_0 = kwargs.get('T_0', 10)
        T_mult = kwargs.get('T_mult', 2)
        eta_min = kwargs.get('eta_min', 0)
        warmup_steps = kwargs.get('warmup_steps', config.WARMUP_STEPS)
        
        scheduler = CosineAnnealingWarmRestartsWithWarmup(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min,
            warmup_steps=warmup_steps
        )
    
    elif scheduler_name == 'step':
        step_size = kwargs.get('step_size', 30)
        gamma = kwargs.get('gamma', 0.1)
        
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
    
    elif scheduler_name == 'exponential':
        gamma = kwargs.get('gamma', 0.95)
        
        scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=gamma
        )
    
    elif scheduler_name == 'reduce_on_plateau':
        mode = kwargs.get('mode', 'max')
        factor = kwargs.get('factor', 0.5)
        patience = kwargs.get('patience', 10)
        min_lr = kwargs.get('min_lr', 1e-7)
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            min_lr=min_lr
        )
    
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_name}")
    
    logger.info(f"创建学习率调度器: {scheduler_name}")
    return scheduler


def compute_metrics(predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        predictions: 预测结果
        labels: 真实标签
    
    Returns:
        指标字典
    """
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    return metrics


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: Union[str, Path],
    filename: str = "checkpoint",
    is_best: bool = False
) -> None:
    """
    保存检查点
    
    Args:
        state: 要保存的状态
        checkpoint_dir: 检查点目录
        filename: 文件名
        is_best: 是否是最佳模型
    """
    checkpoint_dir = Path(checkpoint_dir)
    ensure_dir(checkpoint_dir)
    
    # 保存当前检查点
    checkpoint_path = checkpoint_dir / f"{filename}.pth"
    torch.save(state, checkpoint_path)
    
    # 如果是最佳模型，额外保存一份
    if is_best:
        best_path = checkpoint_dir / "best_model.pth"
        shutil.copyfile(checkpoint_path, best_path)
        logger.info(f"保存最佳模型到: {best_path}")


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    map_location: str = None
) -> Optional[Dict[str, Any]]:
    """
    加载检查点
    
    Args:
        checkpoint_path: 检查点路径
        map_location: 设备映射
    
    Returns:
        加载的状态
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        logger.error(f"检查点文件不存在: {checkpoint_path}")
        return None
    
    try:
        if map_location is None:
            map_location = config.DEVICE
        
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        logger.info(f"成功加载检查点: {checkpoint_path}")
        return checkpoint
    
    except Exception as e:
        logger.error(f"加载检查点失败: {e}")
        return None


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    统计模型参数数量
    
    Args:
        model: 模型
    
    Returns:
        参数统计
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'frozen_parameters': total_params - trainable_params
    }


def get_learning_rates(optimizer: optim.Optimizer) -> List[float]:
    """
    获取优化器中所有参数组的学习率
    
    Args:
        optimizer: 优化器
    
    Returns:
        学习率列表
    """
    return [param_group['lr'] for param_group in optimizer.param_groups]


def set_learning_rates(optimizer: optim.Optimizer, lrs: Union[float, List[float]]) -> None:
    """
    设置优化器中所有参数组的学习率
    
    Args:
        optimizer: 优化器
        lrs: 学习率（单个值或列表）
    """
    if isinstance(lrs, (int, float)):
        lrs = [lrs] * len(optimizer.param_groups)
    
    for param_group, lr in zip(optimizer.param_groups, lrs):
        param_group['lr'] = lr


def warmup_scheduler(
    optimizer: optim.Optimizer,
    current_step: int,
    warmup_steps: int,
    base_lrs: List[float] = None
) -> None:
    """
    预热学习率调度器
    
    Args:
        optimizer: 优化器
        current_step: 当前步数
        warmup_steps: 预热步数
        base_lrs: 基础学习率列表
    """
    if base_lrs is None:
        base_lrs = [param_group['lr'] for param_group in optimizer.param_groups]
    
    if current_step < warmup_steps:
        # 线性预热
        lr_scale = current_step / warmup_steps
        lrs = [base_lr * lr_scale for base_lr in base_lrs]
        set_learning_rates(optimizer, lrs)


def test_train_utils():
    """测试训练工具"""
    logger.info("测试训练工具模块")
    
    # 测试早停机制
    early_stopping = EarlyStopping(patience=3, min_delta=0.01)
    
    scores = [0.5, 0.6, 0.65, 0.64, 0.63, 0.62, 0.61]
    for i, score in enumerate(scores):
        if early_stopping(score):
            print(f"早停触发于第 {i} 轮, 得分: {score}")
            break
        else:
            print(f"第 {i} 轮, 得分: {score}, 计数器: {early_stopping.counter}")
    
    # 测试平均指标计算器
    avg_meter = AverageMeter()
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    for val in values:
        avg_meter.update(val)
        print(f"当前值: {val}, 平均值: {avg_meter.avg:.2f}")
    
    # 测试指标计算
    predictions = np.array([0, 1, 1, 0, 1])
    labels = np.array([0, 1, 0, 0, 1])
    metrics = compute_metrics(predictions, labels)
    print("指标计算结果:", metrics)
    
    print("训练工具测试完成")


if __name__ == "__main__":
    test_train_utils()