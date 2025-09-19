"""
情感分析项目
基于深度学习的中文文本情感分析系统

支持的模型:
- BERT (bert-base-chinese)
- LSTM (双向LSTM)
- TextCNN (文本卷积神经网络)

主要功能:
- 数据处理和增强
- 模型训练和评估
- API服务部署
- 实验管理和可视化
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .config import config
from .data import DataProcessor
from .model import create_model, ModelManager
from .train import Trainer
from .utils import get_logger

__all__ = [
    'config',
    'DataProcessor', 
    'create_model',
    'ModelManager',
    'Trainer',
    'get_logger'
]