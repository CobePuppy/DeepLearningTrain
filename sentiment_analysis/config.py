"""
全局配置文件 - 项目配置管理中心
=================================

这个文件是整个项目的配置管理中心，采用配置驱动的设计理念。

核心设计思想：
1. 集中管理 - 所有配置参数统一管理，避免在代码中硬编码
2. 分类清晰 - 按功能模块分类配置（路径、数据、模型、训练等）
3. 灵活覆盖 - 支持环境变量覆盖，便于不同环境下的参数调整
4. 实验友好 - 自动生成实验目录，支持实验管理和复现
5. 类型安全 - 提供类型提示，减少配置错误

配置分类：
- 路径配置: 项目各模块的文件路径
- 数据配置: 数据文件格式、标签映射、预处理参数
- 模型配置: 各种模型的超参数设置
- 训练配置: 优化器、学习率、早停等训练参数
- 评估配置: 评估指标、验证频率设置
- 部署配置: API服务、批量预测参数
- 硬件配置: GPU/CPU、并行计算设置

使用方式：
from config import config
print(config.BATCH_SIZE)  # 获取批次大小
config.LEARNING_RATE = 1e-5  # 动态修改学习率
"""

import os
from datetime import datetime
from pathlib import Path


class Config:
    # ===================== 路径配置 =====================
    # 这部分定义了项目各模块的文件存储路径，采用相对路径设计便于项目迁移
    
    # 项目根路径 - 自动获取当前文件所在目录作为根路径
    PROJECT_ROOT = Path(__file__).parent.absolute()
    
    # 数据相关路径
    DATA_DIR = PROJECT_ROOT / "data"                    # 数据总目录
    RAW_DATA_DIR = DATA_DIR / "raw"                     # 原始数据存储（用户上传的CSV等）
    PROCESSED_DATA_DIR = DATA_DIR / "processed"         # 处理后数据缓存（DataLoader等）
    
    # 模型相关路径
    MODEL_DIR = PROJECT_ROOT / "model"                  # 模型定义代码目录
    
    # 实验管理路径
    EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"      # 实验结果存储（自动创建子目录）
    
    # 日志文件路径
    LOG_DIR = PROJECT_ROOT / "logs"                     # 全局日志文件存储
    
    # ===================== 数据配置 =====================
    # 这部分定义了数据集的格式、标签映射和预处理参数
    
    # 数据集标识
    DATASET_NAME = "chnsenticorp"                       # 数据集名称（用于路径构建）
    
    # 数据文件命名规范
    TRAIN_FILE = "train.csv"                            # 训练集文件名
    TEST_FILE = "test.csv"                              # 测试集文件名  
    DEV_FILE = "dev.csv"                                # 验证集文件名
    
    # CSV文件列名约定
    TEXT_COLUMN = "text"                                # 文本内容列名
    LABEL_COLUMN = "label"                              # 情感标签列名
    
    # 六维情绪标签映射（数字 -> 中文描述）
    EMOTION_LABELS = {
        0: "愉悦",    # Joy/Happiness - 积极、快乐的情绪
        1: "平淡",    # Neutral/Calm - 中性、平静的情绪
        2: "痛苦",    # Pain/Sadness - 悲伤、痛苦的情绪
        3: "愤慨",    # Anger/Indignation - 愤怒、不满的情绪
        4: "害怕",    # Fear/Anxiety - 恐惧、焦虑的情绪
        5: "决绝"     # Determination/Resolve - 坚定、决断的情绪
    }
    
    # 反向映射：情绪名称到标签ID
    LABEL_TO_ID = {v: k for k, v in EMOTION_LABELS.items()}
    
    # 情绪标签的英文对应（用于API返回和日志记录）
    EMOTION_LABELS_EN = {
        0: "Joy",
        1: "Neutral", 
        2: "Sadness",
        3: "Anger",
        4: "Fear",
        5: "Determination"
    }
    
    # 兼容旧版本的标签映射（保持向后兼容）
    LABEL_MAP = EMOTION_LABELS
    
    # 文本预处理参数
    MAX_LENGTH = 512                                    # 最大序列长度（超过会截断）
    MIN_LENGTH = 5                                      # 最小序列长度（低于会过滤）
    
    # ===================== 模型配置 =====================
    # 这部分定义了各种深度学习模型的超参数，支持多模型架构
    
    # 预训练模型设置
    PRETRAINED_MODEL_NAME = "bert-base-chinese"         # Hugging Face预训练模型名称
    
    # 默认模型类型（可通过命令行参数覆盖）
    MODEL_TYPE = "bert"                                 # 选项: bert, lstm, textcnn
    
    # BERT模型超参数配置
    BERT_CONFIG = {
        "hidden_dropout_prob": 0.1,                    # 隐藏层dropout概率
        "attention_probs_dropout_prob": 0.1,           # 注意力层dropout概率
        "num_labels": 6,                               # 分类类别数（六维情绪）
        "hidden_size": 768                             # 隐藏层维度
    }
    
    # LSTM模型超参数配置
    LSTM_CONFIG = {
        "vocab_size": 50000,                           # 词汇表大小
        "embedding_dim": 300,                          # 词嵌入维度
        "hidden_dim": 256,                             # LSTM隐藏层维度
        "num_layers": 2,                               # LSTM层数
        "dropout": 0.3,                                # Dropout概率
        "bidirectional": True,                         # 是否使用双向LSTM
        "num_classes": 6                               # 分类类别数（六维情绪）
    }
    
    # TextCNN模型超参数配置
    TEXTCNN_CONFIG = {
        "vocab_size": 50000,                           # 词汇表大小
        "embedding_dim": 300,                          # 词嵌入维度
        "num_filters": 100,                            # 每种卷积核的数量
        "filter_sizes": [3, 4, 5],                     # 卷积核尺寸列表
        "dropout": 0.3,                                # Dropout概率
        "num_classes": 6                               # 分类类别数（六维情绪）
    }
    
    # ===================== 训练配置 =====================
    # 基础训练参数
    BATCH_SIZE = 32
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    WARMUP_STEPS = 1000
    WEIGHT_DECAY = 0.01
    
    # 优化器配置
    OPTIMIZER = "adamw"  # adamw, adam, sgd
    
    # 学习率调度器
    SCHEDULER = "linear"  # linear, cosine, polynomial
    
    # 早停配置
    EARLY_STOPPING = {
        "patience": 3,
        "min_delta": 0.001,
        "monitor": "val_f1"
    }
    
    # 梯度裁剪
    MAX_GRAD_NORM = 1.0
    
    # ===================== 评估配置 =====================
    # 评估指标
    METRICS = ["accuracy", "precision", "recall", "f1"]
    
    # 验证集比例
    VAL_SPLIT = 0.1
    
    # 评估频率（每多少步评估一次）
    EVAL_STEPS = 500
    
    # ===================== 部署配置 =====================
    # API配置
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    API_TITLE = "情感分析API"
    API_VERSION = "1.0.0"
    
    # 批量预测配置
    BATCH_PREDICT_SIZE = 1000
    
    # ===================== 日志配置 =====================
    # 日志级别
    LOG_LEVEL = "INFO"
    
    # 日志格式
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Tensorboard配置
    USE_TENSORBOARD = True
    
    # Wandb配置
    USE_WANDB = False
    WANDB_PROJECT = "sentiment-analysis"
    
    # ===================== 硬件配置 =====================
    # 设备配置
    DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    # 多GPU配置
    USE_MULTI_GPU = False
    
    # 混合精度训练
    USE_AMP = True
    
    # 数据加载器配置
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # ===================== 实验配置 =====================
    @classmethod
    def get_experiment_name(cls, model_type=None):
        """生成实验名称"""
        if model_type is None:
            model_type = cls.MODEL_TYPE
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{model_type}_{cls.PRETRAINED_MODEL_NAME.replace('/', '_')}"
    
    @classmethod
    def get_experiment_dir(cls, experiment_name=None):
        """获取实验目录"""
        if experiment_name is None:
            experiment_name = cls.get_experiment_name()
        return cls.EXPERIMENTS_DIR / experiment_name
    
    @classmethod
    def create_experiment_dir(cls, experiment_name=None):
        """创建实验目录"""
        exp_dir = cls.get_experiment_dir(experiment_name)
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        (exp_dir / "model_weights").mkdir(exist_ok=True)
        (exp_dir / "logs").mkdir(exist_ok=True)
        (exp_dir / "results").mkdir(exist_ok=True)
        
        return exp_dir
    
    # ===================== 环境变量覆盖 =====================
    @classmethod
    def from_env(cls):
        """从环境变量更新配置"""
        # 允许通过环境变量覆盖配置
        if os.getenv("BATCH_SIZE"):
            cls.BATCH_SIZE = int(os.getenv("BATCH_SIZE"))
        
        if os.getenv("LEARNING_RATE"):
            cls.LEARNING_RATE = float(os.getenv("LEARNING_RATE"))
        
        if os.getenv("NUM_EPOCHS"):
            cls.NUM_EPOCHS = int(os.getenv("NUM_EPOCHS"))
        
        if os.getenv("MODEL_TYPE"):
            cls.MODEL_TYPE = os.getenv("MODEL_TYPE")
        
        if os.getenv("PRETRAINED_MODEL_NAME"):
            cls.PRETRAINED_MODEL_NAME = os.getenv("PRETRAINED_MODEL_NAME")
        
        return cls


# 全局配置实例
config = Config()

# 自动从环境变量更新配置
config.from_env()