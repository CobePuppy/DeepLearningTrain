"""
模型工具模块
提供模型加载、保存、压缩等工具函数
"""

import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple
from transformers import AutoTokenizer, AutoModel
import json
import pickle
from config import config
from utils.logger import get_logger
from utils.path_utils import ensure_dir, save_json, load_json
from .model_def import create_model

logger = get_logger(__name__)


class ModelManager:
    """模型管理器"""
    
    def __init__(self, model: nn.Module = None, device: str = None):
        self.model = model
        self.device = device or config.DEVICE
        self.model_config = {}
        self.training_args = {}
        
        if self.model is not None:
            self.model.to(self.device)
    
    def save_model(
        self,
        save_dir: Union[str, Path],
        model_name: str = "best_model",
        save_config: bool = True,
        save_tokenizer: bool = True
    ) -> bool:
        """
        保存模型
        
        Args:
            save_dir: 保存目录
            model_name: 模型文件名
            save_config: 是否保存配置
            save_tokenizer: 是否保存tokenizer
        
        Returns:
            是否成功
        """
        try:
            save_dir = Path(save_dir)
            ensure_dir(save_dir)
            
            if self.model is None:
                logger.error("没有要保存的模型")
                return False
            
            # 保存模型权重
            model_path = save_dir / f"{model_name}.pth"
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'model_config': self.model_config,
                'training_args': self.training_args,
            }, model_path)
            
            logger.info(f"模型权重已保存到: {model_path}")
            
            # 保存模型配置
            if save_config:
                config_path = save_dir / f"{model_name}_config.json"
                config_data = {
                    'model_type': getattr(self.model, '__class__').__name__,
                    'model_config': self.model_config,
                    'training_args': self.training_args,
                    'device': self.device
                }
                save_json(config_data, config_path)
                logger.info(f"模型配置已保存到: {config_path}")
            
            # 保存tokenizer（如果是BERT模型）
            if save_tokenizer and hasattr(self.model, 'model_name'):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(self.model.model_name)
                    tokenizer_path = save_dir / f"{model_name}_tokenizer"
                    tokenizer.save_pretrained(tokenizer_path)
                    logger.info(f"Tokenizer已保存到: {tokenizer_path}")
                except Exception as e:
                    logger.warning(f"保存tokenizer失败: {e}")
            
            return True
            
        except Exception as e:
            logger.error(f"保存模型失败: {e}")
            return False
    
    def load_model(
        self,
        load_dir: Union[str, Path],
        model_name: str = "best_model",
        model_type: str = None,
        map_location: str = None
    ) -> bool:
        """
        加载模型
        
        Args:
            load_dir: 加载目录
            model_name: 模型文件名
            model_type: 模型类型
            map_location: 设备映射
        
        Returns:
            是否成功
        """
        try:
            load_dir = Path(load_dir)
            
            if map_location is None:
                map_location = self.device
            
            # 加载模型权重
            model_path = load_dir / f"{model_name}.pth"
            if not model_path.exists():
                logger.error(f"模型文件不存在: {model_path}")
                return False
            
            checkpoint = torch.load(model_path, map_location=map_location)
            
            # 如果没有提供模型，尝试从配置创建
            if self.model is None:
                config_path = load_dir / f"{model_name}_config.json"
                if config_path.exists():
                    config_data = load_json(config_path)
                    model_type = model_type or config_data.get('model_type')
                    model_config = config_data.get('model_config', {})
                    
                    # 从模型类型推断
                    if 'Bert' in model_type:
                        model_type = 'bert'
                    elif 'LSTM' in model_type:
                        model_type = 'lstm'
                    elif 'TextCNN' in model_type:
                        model_type = 'textcnn'
                    
                    self.model = create_model(model_type, model_config)
                    self.model.to(self.device)
                else:
                    logger.error("无法确定模型类型，请提供模型实例或配置文件")
                    return False
            
            # 加载权重
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model_config = checkpoint.get('model_config', {})
            self.training_args = checkpoint.get('training_args', {})
            
            logger.info(f"模型已从 {model_path} 加载")
            return True
            
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if self.model is None:
            return {}
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        info = {
            'model_class': self.model.__class__.__name__,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'frozen_parameters': total_params - trainable_params,
            'device': next(self.model.parameters()).device.type if total_params > 0 else 'unknown',
            'model_config': self.model_config,
            'training_args': self.training_args
        }
        
        return info
    
    def print_model_info(self):
        """打印模型信息"""
        info = self.get_model_info()
        
        if not info:
            print("没有加载模型")
            return
        
        print("=" * 50)
        print("模型信息")
        print("=" * 50)
        print(f"模型类别: {info['model_class']}")
        print(f"总参数数量: {info['total_parameters']:,}")
        print(f"可训练参数: {info['trainable_parameters']:,}")
        print(f"冻结参数: {info['frozen_parameters']:,}")
        print(f"设备: {info['device']}")
        print("=" * 50)
    
    def freeze_layers(self, layer_names: list = None, freeze_embeddings: bool = True):
        """
        冻结指定层
        
        Args:
            layer_names: 要冻结的层名称列表
            freeze_embeddings: 是否冻结嵌入层
        """
        if self.model is None:
            logger.error("没有要冻结的模型")
            return
        
        frozen_count = 0
        
        for name, param in self.model.named_parameters():
            should_freeze = False
            
            # 根据层名称冻结
            if layer_names:
                for layer_name in layer_names:
                    if layer_name in name:
                        should_freeze = True
                        break
            
            # 冻结嵌入层
            if freeze_embeddings and 'embedding' in name.lower():
                should_freeze = True
            
            if should_freeze:
                param.requires_grad = False
                frozen_count += param.numel()
        
        logger.info(f"已冻结 {frozen_count:,} 个参数")
    
    def unfreeze_layers(self, layer_names: list = None, unfreeze_all: bool = False):
        """
        解冻指定层
        
        Args:
            layer_names: 要解冻的层名称列表
            unfreeze_all: 是否解冻所有层
        """
        if self.model is None:
            logger.error("没有要解冻的模型")
            return
        
        unfrozen_count = 0
        
        for name, param in self.model.named_parameters():
            should_unfreeze = unfreeze_all
            
            # 根据层名称解冻
            if not unfreeze_all and layer_names:
                for layer_name in layer_names:
                    if layer_name in name:
                        should_unfreeze = True
                        break
            
            if should_unfreeze:
                param.requires_grad = True
                unfrozen_count += param.numel()
        
        logger.info(f"已解冻 {unfrozen_count:,} 个参数")
    
    def get_layer_names(self) -> list:
        """获取所有层的名称"""
        if self.model is None:
            return []
        
        return [name for name, _ in self.model.named_parameters()]
    
    def move_to_device(self, device: str):
        """移动模型到指定设备"""
        if self.model is None:
            logger.error("没有要移动的模型")
            return
        
        self.device = device
        self.model.to(device)
        logger.info(f"模型已移动到: {device}")


def load_pretrained_weights(
    model: nn.Module,
    pretrained_path: Union[str, Path],
    strict: bool = True,
    exclude_keys: list = None
) -> bool:
    """
    加载预训练权重
    
    Args:
        model: 目标模型
        pretrained_path: 预训练权重路径
        strict: 是否严格匹配
        exclude_keys: 要排除的键
    
    Returns:
        是否成功
    """
    try:
        pretrained_path = Path(pretrained_path)
        
        if not pretrained_path.exists():
            logger.error(f"预训练权重文件不存在: {pretrained_path}")
            return False
        
        # 加载权重
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # 排除指定键
        if exclude_keys:
            state_dict = {k: v for k, v in state_dict.items() 
                         if not any(exclude_key in k for exclude_key in exclude_keys)}
        
        # 加载权重
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
        
        if missing_keys:
            logger.warning(f"缺少的键: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"意外的键: {unexpected_keys}")
        
        logger.info(f"成功加载预训练权重: {pretrained_path}")
        return True
        
    except Exception as e:
        logger.error(f"加载预训练权重失败: {e}")
        return False


def convert_model_to_half(model: nn.Module) -> nn.Module:
    """
    将模型转换为半精度
    
    Args:
        model: 输入模型
    
    Returns:
        半精度模型
    """
    try:
        model = model.half()
        logger.info("模型已转换为半精度")
        return model
    except Exception as e:
        logger.error(f"转换半精度失败: {e}")
        return model


def get_model_size(model: nn.Module) -> Dict[str, float]:
    """
    获取模型大小信息
    
    Args:
        model: 模型
    
    Returns:
        模型大小信息
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    
    return {
        'parameter_size_bytes': param_size,
        'buffer_size_bytes': buffer_size,
        'total_size_bytes': param_size + buffer_size,
        'total_size_mb': size_mb
    }


def optimize_model_for_inference(model: nn.Module) -> nn.Module:
    """
    优化模型用于推理
    
    Args:
        model: 输入模型
    
    Returns:
        优化后的模型
    """
    # 设置为评估模式
    model.eval()
    
    # 禁用梯度计算
    for param in model.parameters():
        param.requires_grad = False
    
    # 如果支持，使用JIT编译
    try:
        model = torch.jit.optimize_for_inference(torch.jit.script(model))
        logger.info("模型已使用JIT优化")
    except Exception as e:
        logger.warning(f"JIT优化失败: {e}")
    
    return model


def test_model_manager():
    """测试模型管理器"""
    from .model_def import create_model
    
    # 创建测试模型
    model = create_model("lstm", {"vocab_size": 1000})
    
    # 创建模型管理器
    manager = ModelManager(model)
    
    # 打印模型信息
    manager.print_model_info()
    
    # 测试保存和加载
    test_dir = config.PROJECT_ROOT / "test_model_save"
    
    # 保存模型
    if manager.save_model(test_dir, "test_model"):
        print("模型保存成功")
        
        # 创建新的管理器并加载模型
        new_manager = ModelManager()
        if new_manager.load_model(test_dir, "test_model"):
            print("模型加载成功")
            new_manager.print_model_info()
        else:
            print("模型加载失败")
    else:
        print("模型保存失败")
    
    # 清理测试文件
    import shutil
    if test_dir.exists():
        shutil.rmtree(test_dir)
        print("清理测试文件完成")


if __name__ == "__main__":
    test_model_manager()