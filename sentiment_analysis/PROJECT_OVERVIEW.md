"""
深度学习情感分析项目 - 功能详解
=====================================

这是一个完整的基于深度学习的中文文本情感分析系统，支持从数据处理到模型部署的全流程。

=== 🎯 项目整体功能 ===

本项目实现了一个完整的情感分析系统，能够：
1. 自动判断中文文本的情感倾向（正面/负面）
2. 支持多种深度学习模型（BERT、LSTM、TextCNN）
3. 提供完整的训练、评估、部署流程
4. 具备工业级的实验管理和日志记录功能

=== 📁 项目架构说明 ===

sentiment_analysis/
├── config.py              # 🔧 全局配置管理中心
├── run.py                 # 🚀 项目主入口（命令行界面）
├── requirements.txt       # 📦 Python依赖包列表
├── README.md             # 📖 项目使用文档
├── __init__.py           # 🏗️ 项目包初始化
│
├── data/                 # 📊 数据处理模块
│   ├── __init__.py       
│   ├── data_processor.py  # 核心：数据清洗、分词、编码
│   ├── raw/              # 原始数据存储
│   └── processed/        # 处理后数据缓存
│
├── model/                # 🧠 模型定义模块
│   ├── __init__.py       
│   ├── model_def.py      # 核心：BERT/LSTM/TextCNN模型定义
│   └── model_utils.py    # 辅助：模型保存、加载、管理
│
├── train/                # 🏋️ 训练模块
│   ├── __init__.py       
│   ├── trainer.py        # 核心：训练循环、验证逻辑
│   └── train_utils.py    # 辅助：优化器、调度器、早停
│
├── eval/                 # 📊 评估模块（待实现）
│   ├── evaluator.py      # 核心：模型评估、指标计算
│   └── eval_utils.py     # 辅助：混淆矩阵、错误分析
│
├── deploy/               # 🌐 部署模块（待实现）
│   ├── api.py            # 核心：FastAPI服务接口
│   └── deploy_utils.py   # 辅助：模型推理、批量预测
│
├── utils/                # 🛠️ 通用工具模块
│   ├── __init__.py       
│   ├── logger.py         # 日志系统：多级日志、实验记录
│   ├── data_aug.py       # 数据增强：同义词替换、噪声添加
│   └── path_utils.py     # 路径工具：文件操作、序列化
│
└── experiments/          # 🔬 实验记录（自动生成）
    └── YYYYMMDD_HHMMSS_model_type/
        ├── model_weights/    # 模型权重文件
        ├── logs/            # 训练日志
        ├── tensorboard/     # TensorBoard可视化
        └── results/         # 评估结果

=== 🔍 各模块详细功能 ===

1. 📊 DATA模块 - 数据处理中枢
   ────────────────────────────
   ┌─ data_processor.py
   │  ├── TextDataset: PyTorch数据集封装
   │  │   └── 根据模型类型提供不同的数据编码
   │  └── DataProcessor: 数据处理控制器
   │      ├── clean_text(): 文本清洗（去噪、规范化）
   │      ├── segment_text(): 中文分词（jieba）
   │      ├── build_vocab(): 词汇表构建（传统模型）
   │      ├── load_tokenizer(): BERT tokenizer加载
   │      ├── preprocess_data(): 数据预处理流程
   │      ├── create_datasets(): 数据集划分
   │      └── process_pipeline(): 完整处理流水线

2. 🧠 MODEL模块 - 模型定义中心
   ──────────────────────────
   ┌─ model_def.py
   │  ├── BertForSentimentClassification: BERT情感分类
   │  │   └── 基于预训练BERT + 分类头
   │  ├── LSTMSentimentClassifier: LSTM情感分类
   │  │   └── 词嵌入 + 双向LSTM + 全连接
   │  ├── TextCNNSentimentClassifier: CNN情感分类
   │  │   └── 词嵌入 + 多尺度卷积 + 池化
   │  └── create_model(): 统一模型创建接口
   │
   └─ model_utils.py
      └── ModelManager: 模型管理器
          ├── save_model(): 模型保存
          ├── load_model(): 模型加载
          ├── freeze_layers(): 层冻结
          └── get_model_info(): 模型信息统计

3. 🏋️ TRAIN模块 - 训练控制中心
   ──────────────────────────
   ┌─ trainer.py
   │  └── Trainer: 训练器主控类
   │      ├── train_epoch(): 单轮训练
   │      ├── validate_epoch(): 单轮验证
   │      ├── train(): 完整训练流程
   │      ├── evaluate(): 模型评估
   │      └── predict(): 模型预测
   │
   └─ train_utils.py
      ├── EarlyStopping: 早停机制
      ├── AverageMeter: 指标统计
      ├── create_optimizer(): 优化器创建
      ├── create_scheduler(): 学习率调度器
      └── compute_metrics(): 评估指标计算

4. 🛠️ UTILS模块 - 通用工具箱
   ─────────────────────────
   ┌─ logger.py
   │  ├── ColoredFormatter: 彩色日志格式
   │  ├── ExperimentLogger: 实验日志记录
   │  └── MetricsLogger: 指标记录器
   │
   ├─ data_aug.py
   │  └── TextAugmenter: 文本数据增强器
   │      ├── synonym_replacement(): 同义词替换
   │      ├── random_insertion(): 随机插入
   │      ├── random_swap(): 随机交换
   │      └── add_noise(): 噪声添加
   │
   └─ path_utils.py
      ├── ensure_dir(): 目录创建
      ├── save_json/load_json(): JSON序列化
      ├── save_pickle/load_pickle(): Pickle序列化
      └── 各种文件操作工具

5. 🔧 CONFIG模块 - 配置管理中心
   ──────────────────────────
   └── config.py
       ├── 路径配置: 各模块文件路径
       ├── 数据配置: 数据格式、标签映射
       ├── 模型配置: BERT/LSTM/TextCNN参数
       ├── 训练配置: 学习率、批次大小、早停
       ├── 评估配置: 评估指标、验证频率
       └── 硬件配置: GPU/CPU、混合精度

6. 🚀 RUN模块 - 命令行界面
   ────────────────────────
   └── run.py
       ├── process: 数据处理模式
       ├── train: 模型训练模式
       ├── eval: 模型评估模式
       ├── predict: 文本预测模式
       └── api: 服务部署模式

=== 🔄 数据流程图 ===

原始文本数据
     ↓
[数据加载] ← data_processor.load_data()
     ↓
[文本清洗] ← data_processor.clean_text()
     ↓
[分词处理] ← data_processor.segment_text()
     ↓
[编码转换] ← tokenizer (BERT) / build_vocab (传统)
     ↓
[数据集划分] ← data_processor.create_datasets()
     ↓
[DataLoader创建] ← data_processor.create_dataloaders()
     ↓
[模型训练] ← trainer.train()
     ↓
[模型评估] ← trainer.evaluate()
     ↓
[结果保存] ← experiment_logger
     ↓
[模型部署] ← FastAPI服务

=== 🎛️ 使用流程 ===

1. 环境准备：pip install -r requirements.txt
2. 数据准备：将CSV文件放入data/raw/目录
3. 数据处理：python run.py process --data_file your_data.csv
4. 模型训练：python run.py train --model_type bert
5. 模型评估：python run.py eval --model_path experiments/your_exp
6. 文本预测：python run.py predict --text "要分析的文本"
7. 服务部署：python run.py api --model_path experiments/your_exp

=== 🎯 核心创新点 ===

1. 模块化设计 - 每个模块职责单一，易于维护扩展
2. 配置驱动 - 所有参数集中管理，支持环境变量覆盖
3. 多模型支持 - 统一接口支持BERT、LSTM、TextCNN
4. 实验管理 - 自动创建实验目录，完整记录训练过程
5. 工业级特性 - 混合精度、早停、学习率调度、梯度裁剪
6. 易用性 - 一键运行，命令行界面，详细文档

这个项目为深度学习情感分析提供了一个完整、专业、易用的解决方案！
"""