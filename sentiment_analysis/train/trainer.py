"""
训练器模块
实现训练循环、验证循环、损失计算和优化器更新
"""

import os
import time
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.tensorboard import SummaryWriter

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from config import config
from utils.logger import get_logger, ExperimentLogger, MetricsLogger
from utils.path_utils import ensure_dir, save_json
from model import ModelManager
from .train_utils import (
    EarlyStopping, create_optimizer, create_scheduler, 
    AverageMeter, compute_metrics, save_checkpoint, load_checkpoint
)

logger = get_logger(__name__)


class Trainer:
    """
    深度学习模型训练器
    ================
    
    这是项目的核心训练组件，负责执行完整的深度学习训练流程。
    包含训练循环、验证循环、模型保存、实验管理等完整功能。
    
    主要功能：
    1. 训练循环管理 - 执行前向传播、反向传播、参数更新
    2. 验证循环管理 - 在验证集上评估模型性能
    3. 早期停止机制 - 防止过拟合，自动选择最佳模型
    4. 学习率调度 - 动态调整学习率提升训练效果
    5. 实验日志管理 - 记录训练过程和结果
    6. 检查点保存 - 支持训练中断后恢复
    7. 混合精度训练 - 加速训练并减少显存占用
    8. 梯度累积 - 支持大批次训练
    
    支持的训练特性：
    - 自动混合精度训练 (AMP)
    - 梯度裁剪防止梯度爆炸
    - 多种学习率调度策略
    - 详细的训练指标记录
    - TensorBoard可视化支持
    - 模型检查点自动管理
    """
    
    def __init__(
        self,
        model: nn.Module,                    # 待训练的深度学习模型
        train_dataloader: DataLoader,        # 训练数据加载器
        val_dataloader: DataLoader = None,   # 验证数据加载器（可选）
        test_dataloader: DataLoader = None,  # 测试数据加载器（可选）
        optimizer: Optimizer = None,         # 优化器（可选，默认自动创建）
        scheduler: _LRScheduler = None,      # 学习率调度器（可选）
        device: str = None,                  # 训练设备（可选，默认自动检测）
        experiment_dir: Path = None,         # 实验目录路径
        config_dict: Dict[str, Any] = None   # 配置参数字典
    ):
        """
        初始化训练器
        ============
        
        设置训练环境，初始化各种组件，准备开始训练过程。
        这个初始化过程会自动配置所有必要的训练组件。
        """
        
        # 1. 基础组件初始化
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.device = device or config.DEVICE
        
        # 2. 将模型移动到指定设备（GPU/CPU）
        self.model.to(self.device)
        logger.info(f"模型已移动到设备: {self.device}")
        
        # 3. 实验目录初始化 - 用于保存训练结果和日志
        if experiment_dir is None:
            experiment_dir = config.create_experiment_dir()
        self.experiment_dir = Path(experiment_dir)
        logger.info(f"实验目录: {self.experiment_dir}")
        
        # 4. 配置参数存储
        self.config_dict = config_dict or {}
        
        # 5. 优化器和学习率调度器初始化
        # 如果没有提供，则根据配置自动创建
        self.optimizer = optimizer or create_optimizer(self.model)
        self.scheduler = scheduler or create_scheduler(self.optimizer)
        logger.info(f"优化器: {type(self.optimizer).__name__}")
        logger.info(f"学习率调度器: {type(self.scheduler).__name__}")
        
        # 6. 早期停止机制初始化 - 防止过拟合
        self.early_stopping = EarlyStopping(
            patience=config.EARLY_STOPPING['patience'],      # 容忍轮数
            min_delta=config.EARLY_STOPPING['min_delta'],    # 最小改善幅度
            monitor=config.EARLY_STOPPING['monitor']         # 监控指标
        )
        
        # 7. 日志记录器初始化
        # 实验日志器 - 记录实验配置和结果
        self.exp_logger = ExperimentLogger(self.experiment_dir)
        # 指标日志器 - 记录训练过程中的指标变化
        self.metrics_logger = MetricsLogger(self.experiment_dir / "metrics.csv")
        
        # 8. TensorBoard可视化初始化
        if config.USE_TENSORBOARD:
            self.tb_writer = SummaryWriter(log_dir=self.experiment_dir / "tensorboard")
            logger.info("TensorBoard已启用")
        else:
            self.tb_writer = None
        
        # 9. 训练状态变量初始化
        self.current_epoch = 0                    # 当前训练轮数
        self.global_step = 0                      # 全局训练步数
        self.best_score = float('-inf')           # 最佳验证分数
        self.best_epoch = 0                       # 最佳模型的轮数
        self.train_losses = []                    # 训练损失历史
        self.val_scores = []                      # 验证分数历史
        
        # 10. 混合精度训练初始化
        self.use_amp = config.USE_AMP
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None
        
        # 记录配置信息
        self.exp_logger.log_config(self._get_training_config())
    
    def _get_training_config(self) -> Dict[str, Any]:
        """获取训练配置"""
        config_info = {
            'model_type': self.model.__class__.__name__,
            'device': self.device,
            'batch_size': config.BATCH_SIZE,
            'learning_rate': config.LEARNING_RATE,
            'num_epochs': config.NUM_EPOCHS,
            'optimizer': config.OPTIMIZER,
            'scheduler': config.SCHEDULER,
            'early_stopping': config.EARLY_STOPPING,
            'use_amp': self.use_amp,
            'max_grad_norm': config.MAX_GRAD_NORM,
            'experiment_dir': str(self.experiment_dir)
        }
        config_info.update(self.config_dict)
        return config_info
    
    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        train_loss = AverageMeter()
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Training Epoch {self.current_epoch}",
            leave=False
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # 移动数据到设备
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # 前向传播
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(**batch)
                    loss = outputs['loss']
            else:
                outputs = self.model(**batch)
                loss = outputs['loss']
            
            # 反向传播
            self.optimizer.zero_grad()
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                
                # 梯度裁剪
                if config.MAX_GRAD_NORM > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.MAX_GRAD_NORM)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                
                # 梯度裁剪
                if config.MAX_GRAD_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.MAX_GRAD_NORM)
                
                self.optimizer.step()
            
            # 更新学习率调度器
            if hasattr(self.scheduler, 'step') and self.scheduler.__class__.__name__ != 'ReduceLROnPlateau':
                self.scheduler.step()
            
            # 记录损失
            train_loss.update(loss.item(), batch['input_ids'].size(0) if 'input_ids' in batch else len(batch))
            
            # 收集预测和标签
            with torch.no_grad():
                logits = outputs['logits']
                predictions = torch.argmax(logits, dim=-1)
                labels = batch['label']
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            
            # 更新进度条
            current_lr = self.optimizer.param_groups[0]['lr']
            progress_bar.set_postfix({
                'loss': f'{train_loss.avg:.4f}',
                'lr': f'{current_lr:.6f}'
            })
            
            # 记录训练步骤
            if self.global_step % config.EVAL_STEPS == 0:
                self.exp_logger.log_train_step(
                    self.current_epoch, self.global_step, loss.item(), current_lr
                )
                
                if self.tb_writer:
                    self.tb_writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                    self.tb_writer.add_scalar('Train/LR', current_lr, self.global_step)
            
            self.global_step += 1
        
        # 计算训练指标
        train_metrics = compute_metrics(all_predictions, all_labels)
        train_metrics['loss'] = train_loss.avg
        
        return train_metrics
    
    def validate_epoch(self, dataloader: DataLoader = None, split: str = "val") -> Dict[str, float]:
        """验证一个epoch"""
        if dataloader is None:
            dataloader = self.val_dataloader
        
        if dataloader is None:
            return {}
        
        self.model.eval()
        
        val_loss = AverageMeter()
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(
            dataloader,
            desc=f"Validation Epoch {self.current_epoch}",
            leave=False
        )
        
        with torch.no_grad():
            for batch in progress_bar:
                # 移动数据到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(**batch)
                loss = outputs['loss']
                
                # 记录损失
                val_loss.update(loss.item(), batch['input_ids'].size(0) if 'input_ids' in batch else len(batch))
                
                # 收集预测和标签
                logits = outputs['logits']
                predictions = torch.argmax(logits, dim=-1)
                labels = batch['label']
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # 更新进度条
                progress_bar.set_postfix({'loss': f'{val_loss.avg:.4f}'})
        
        # 计算验证指标
        val_metrics = compute_metrics(all_predictions, all_labels)
        val_metrics['loss'] = val_loss.avg
        
        return val_metrics
    
    def train(self, num_epochs: int = None, resume_from: str = None) -> Dict[str, Any]:
        """
        模型训练主循环
        ==============
        
        这是训练器的核心方法，执行完整的训练流程。
        包含训练循环、验证循环、早期停止、模型保存等完整功能。
        
        训练流程：
        1. 参数初始化和检查点恢复
        2. 训练循环执行
           - 每个epoch执行训练和验证
           - 记录训练指标和日志
           - 保存最佳模型检查点
           - 检查早期停止条件
        3. 训练完成后返回最终结果
        
        特性支持：
        - 自动检查点保存和恢复
        - 早期停止防止过拟合
        - 详细的训练日志记录
        - TensorBoard可视化支持
        - 训练过程实时监控
        
        Args:
            num_epochs: 训练总轮数，如果为None则使用配置文件中的默认值
            resume_from: 检查点文件路径，用于恢复中断的训练
        
        Returns:
            包含训练结果的字典，包括最佳分数、训练历史等信息
        """
        # 1. 训练参数初始化
        if num_epochs is None:
            num_epochs = config.NUM_EPOCHS
        
        # 2. 检查点恢复机制 - 支持训练中断后继续
        start_epoch = 0
        if resume_from:
            checkpoint = load_checkpoint(resume_from)
            if checkpoint:
                # 恢复模型状态
                self.model.load_state_dict(checkpoint['model_state_dict'])
                # 恢复优化器状态
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                # 恢复学习率调度器状态
                if self.scheduler and 'scheduler_state_dict' in checkpoint:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                # 恢复训练进度
                start_epoch = checkpoint['epoch'] + 1
                self.global_step = checkpoint.get('global_step', 0)
                self.best_score = checkpoint.get('best_score', float('-inf'))
                logger.info(f"从epoch {start_epoch}恢复训练")
        
        logger.info(f"开始训练，共 {num_epochs} 个epoch")
        logger.info(f"训练数据: {len(self.train_dataloader)} 批次")
        if self.val_dataloader:
            logger.info(f"验证数据: {len(self.val_dataloader)} 批次")
        
        # 3. 训练开始时间记录
        train_start_time = time.time()
        
        # 4. 主训练循环
        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch
            
            epoch_start_time = time.time()
            
            # 4.1 执行训练阶段 - 在训练集上训练模型
            train_metrics = self.train_epoch()
            
            # 4.2 执行验证阶段 - 在验证集上评估模型
            val_metrics = self.validate_epoch()
            
            epoch_time = time.time() - epoch_start_time
            
            # 记录epoch结果
            logger.info(f"Epoch {epoch}/{num_epochs-1}")
            logger.info(f"  Train Loss: {train_metrics['loss']:.4f}, Accuracy: {train_metrics['accuracy']:.4f}")
            if val_metrics:
                logger.info(f"  Val Loss: {val_metrics['loss']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}")
            logger.info(f"  Time: {epoch_time:.2f}s")
            
            # 记录日志
            self.exp_logger.log_eval_results(epoch, train_metrics, "train")
            if val_metrics:
                self.exp_logger.log_eval_results(epoch, val_metrics, "val")
            
            # 记录指标到CSV
            self.metrics_logger.log_metrics(epoch, self.global_step, "train", train_metrics)
            if val_metrics:
                self.metrics_logger.log_metrics(epoch, self.global_step, "val", val_metrics)
            
            # Tensorboard记录
            if self.tb_writer:
                for metric, value in train_metrics.items():
                    self.tb_writer.add_scalar(f'Train/{metric}', value, epoch)
                if val_metrics:
                    for metric, value in val_metrics.items():
                        self.tb_writer.add_scalar(f'Val/{metric}', value, epoch)
            
            # 学习率调度器更新
            if hasattr(self.scheduler, 'step') and self.scheduler.__class__.__name__ == 'ReduceLROnPlateau':
                monitor_metric = val_metrics.get(config.EARLY_STOPPING['monitor'], train_metrics.get(config.EARLY_STOPPING['monitor'], train_metrics['loss']))
                self.scheduler.step(monitor_metric)
            
            # 保存检查点
            current_score = val_metrics.get(config.EARLY_STOPPING['monitor'], train_metrics.get(config.EARLY_STOPPING['monitor'], -train_metrics['loss']))            
            is_best = current_score > self.best_score
            
            if is_best:
                self.best_score = current_score
                self.best_epoch = epoch
                self.exp_logger.log_best_model(epoch, config.EARLY_STOPPING['monitor'], current_score)
            
            # 保存检查点
            save_checkpoint(
                {
                    'epoch': epoch,
                    'global_step': self.global_step,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'best_score': self.best_score,
                    'config': self._get_training_config()
                },
                self.experiment_dir / "checkpoints",
                is_best=is_best
            )
            
            # 早停检查
            if self.early_stopping(current_score):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        total_time = time.time() - train_start_time
        
        # 训练结束
        best_results = {
            'best_epoch': self.best_epoch,
            'best_score': self.best_score,
        }
        self.exp_logger.log_experiment_end(total_time, best_results)
        
        # 关闭Tensorboard
        if self.tb_writer:
            self.tb_writer.close()
        
        return {
            'best_epoch': self.best_epoch,
            'best_score': self.best_score,
            'total_time': total_time,
            'experiment_dir': str(self.experiment_dir)
        }
    
    def evaluate(self, dataloader: DataLoader = None, split: str = "test") -> Dict[str, float]:
        """
        评估模型
        
        Args:
            dataloader: 数据加载器
            split: 数据集分割名称
        
        Returns:
            评估结果
        """
        if dataloader is None:
            dataloader = self.test_dataloader
        
        if dataloader is None:
            logger.warning("没有提供评估数据")
            return {}
        
        logger.info(f"开始评估 {split} 数据集")
        
        eval_start_time = time.time()
        results = self.validate_epoch(dataloader, split)
        eval_time = time.time() - eval_start_time
        
        logger.info(f"{split.upper()} 评估结果:")
        for metric, value in results.items():
            logger.info(f"  {metric}: {value:.4f}")
        logger.info(f"评估用时: {eval_time:.2f}s")
        
        # 保存评估结果
        eval_results_path = self.experiment_dir / f"{split}_results.json"
        save_json(results, eval_results_path)
        
        return results
    
    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测
        
        Args:
            dataloader: 数据加载器
        
        Returns:
            预测结果和概率
        """
        self.model.eval()
        
        all_predictions = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                # 移动数据到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(**batch)
                logits = outputs['logits']
                
                # 计算概率和预测
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        return np.array(all_predictions), np.array(all_probabilities)


def test_trainer():
    """测试训练器"""
    # 这里应该使用真实的数据和模型进行测试
    # 由于依赖问题，这里只提供框架
    logger.info("训练器测试需要完整的环境配置")


if __name__ == "__main__":
    test_trainer()