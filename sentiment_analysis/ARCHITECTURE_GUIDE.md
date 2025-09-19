# 深度学习情感分析项目架构指南

## 📋 项目概述

这是一个基于深度学习的中文情感分析项目，支持多种神经网络架构，提供完整的训练、评估和部署流程。项目采用模块化设计，支持实验管理、配置驱动和生产环境部署。

### 🎯 核心功能

- **多模型支持**: BERT、LSTM、TextCNN三种架构
- **完整流程**: 数据处理→模型训练→评估→部署
- **实验管理**: 自动化实验目录和结果记录
- **生产就绪**: FastAPI部署和批量推理支持

## 🏗️ 项目架构

```
sentiment_analysis/
├── 📁 config/              # 配置管理
├── 📁 data/                # 数据处理模块
├── 📁 model/               # 模型定义模块
├── 📁 train/               # 训练模块
├── 📁 eval/                # 评估模块
├── 📁 deploy/              # 部署模块
├── 📁 utils/               # 工具模块
├── 📁 notebooks/           # Jupyter分析笔记
├── 📁 experiments/         # 实验结果存储
├── 📁 logs/                # 日志文件
└── 📁 tests/               # 单元测试
```

## 🔧 核心模块详解

### 1. 配置管理模块 (`config/`)

**核心文件**: `config.py`

**功能说明**:
- 集中管理所有项目配置参数
- 支持多环境配置（开发、测试、生产）
- 自动创建实验目录和文件路径管理
- 模型超参数统一配置

**关键配置类别**:
```python
# 路径配置
DATA_PATHS = {...}          # 数据文件路径
MODEL_PATHS = {...}         # 模型保存路径
LOG_PATHS = {...}           # 日志文件路径

# 模型配置
BERT_CONFIG = {...}         # BERT模型参数
LSTM_CONFIG = {...}         # LSTM模型参数
TEXTCNN_CONFIG = {...}      # TextCNN模型参数

# 训练配置
TRAINING_CONFIG = {...}     # 训练超参数
OPTIMIZER_CONFIG = {...}    # 优化器配置
SCHEDULER_CONFIG = {...}    # 学习率调度配置
```

### 2. 数据处理模块 (`data/`)

**核心文件**: `data_processor.py`

**功能说明**:
- 原始文本预处理和清洗
- 中文分词和标准化处理
- 词汇表构建和管理
- PyTorch DataLoader创建
- 数据增强和平衡采样

**处理流程**:
```
原始文本 → 清洗 → 分词 → 编码 → DataLoader
     ↓
  数据增强 ← 词汇表 ← 标准化 ← 去噪
```

**核心类**:
- `TextDataset`: PyTorch数据集类
- `DataProcessor`: 数据处理主类
- `DataAugmentor`: 数据增强工具

### 3. 模型定义模块 (`model/`)

**核心文件**: `model_def.py`, `model_utils.py`

**功能说明**:
- 三种深度学习模型实现
- 模型工厂函数统一创建接口
- 模型管理和优化工具
- 预训练模型加载和配置

**支持的模型架构**:

#### 3.1 BERT模型
```python
class BertForSentimentClassification:
    - 基于预训练BERT的情感分类器
    - 支持参数冻结和微调
    - 适用于高精度要求的任务
```

#### 3.2 LSTM模型  
```python
class LSTMSentimentClassifier:
    - 双向LSTM + 注意力机制
    - 支持多层堆叠
    - 适用于序列建模任务
```

#### 3.3 TextCNN模型
```python
class TextCNNSentimentClassifier:
    - 多尺度卷积特征提取
    - 快速训练和推理
    - 适用于大规模数据处理
```

### 4. 训练模块 (`train/`)

**核心文件**: `trainer.py`, `train_utils.py`

**功能说明**:
- 完整的训练循环实现
- 自动混合精度训练支持
- 早期停止和模型保存
- 实验管理和日志记录
- 检查点恢复机制

**训练器特性**:
```python
class Trainer:
    - 训练/验证循环管理
    - 早期停止防止过拟合  
    - 自动保存最佳模型
    - TensorBoard可视化
    - 梯度累积支持
    - 学习率调度
```

**训练流程**:
```
数据加载 → 模型前向 → 损失计算 → 反向传播 → 参数更新
    ↓
验证评估 → 早期停止检查 → 模型保存 → 日志记录
```

### 5. 评估模块 (`eval/`)

**核心文件**: `evaluator.py`, `eval_utils.py`

**功能说明**:
- 多维度模型性能评估
- 详细的错误分析报告
- 可视化结果展示
- 模型对比分析

**评估指标**:
- 准确率、精确率、召回率、F1分数
- 混淆矩阵和分类报告
- ROC曲线和AUC指标
- 错误样本分析

### 6. 部署模块 (`deploy/`)

**核心文件**: `api.py`, `deploy_utils.py`

**功能说明**:
- FastAPI web服务部署
- 批量推理接口
- 模型加载和缓存
- 请求限流和监控

**API接口**:
```python
POST /predict          # 单文本预测
POST /batch_predict    # 批量预测
GET /model_info        # 模型信息
GET /health           # 健康检查
```

### 7. 工具模块 (`utils/`)

**功能说明**:
- 日志系统和实验记录
- 路径管理和文件操作
- 数据增强和预处理工具
- 可视化和绘图函数

**主要工具**:
- `logger.py`: 多级日志系统
- `path_utils.py`: 路径管理工具
- `data_utils.py`: 数据处理辅助
- `plot_utils.py`: 可视化工具

## 🚀 使用流程

### 1. 数据准备
```bash
python run.py process --data_path data/raw/
```

### 2. 模型训练
```bash
# BERT模型训练
python run.py train --model_type bert --experiment_name bert_exp

# LSTM模型训练  
python run.py train --model_type lstm --experiment_name lstm_exp

# TextCNN模型训练
python run.py train --model_type textcnn --experiment_name textcnn_exp
```

### 3. 模型评估
```bash
python run.py eval --model_path experiments/bert_exp/best_model.pth
```

### 4. 服务部署
```bash
python run.py api --model_path experiments/bert_exp/best_model.pth
```

### 5. 单文本预测
```bash
python run.py predict --text "这部电影真的很好看" --model_path experiments/bert_exp/best_model.pth
```

## 📊 实验管理

### 实验目录结构
```
experiments/
└── {experiment_name}_{timestamp}/
    ├── config.yaml              # 实验配置
    ├── model_config.json        # 模型配置
    ├── best_model.pth          # 最佳模型
    ├── last_checkpoint.pth     # 最新检查点
    ├── training_log.txt        # 训练日志
    ├── metrics.csv             # 指标记录
    ├── plots/                  # 可视化图表
    │   ├── loss_curve.png
    │   ├── metrics_curve.png
    │   └── confusion_matrix.png
    └── tensorboard/            # TensorBoard日志
```

### 配置参数说明

#### 训练配置
```yaml
# 基础训练参数
batch_size: 32                  # 批次大小
num_epochs: 50                  # 训练轮数
learning_rate: 2e-5             # 学习率
weight_decay: 0.01              # 权重衰减

# 优化器配置
optimizer: "AdamW"              # 优化器类型
scheduler: "linear"             # 学习率调度
warmup_steps: 500               # 预热步数

# 早期停止
patience: 5                     # 早停耐心值
min_delta: 0.001               # 最小改善幅度
```

#### 模型配置
```yaml
# BERT配置
bert:
  model_name: "bert-base-chinese"
  freeze_bert: false
  hidden_dropout_prob: 0.1

# LSTM配置  
lstm:
  embedding_dim: 300
  hidden_dim: 256
  num_layers: 2
  bidirectional: true

# TextCNN配置
textcnn:
  embedding_dim: 300
  num_filters: 128
  filter_sizes: [3, 4, 5]
```

## 🔍 性能优化

### 训练优化
- **混合精度训练**: 减少显存占用，加速训练
- **梯度累积**: 支持大批次训练
- **数据并行**: 多GPU训练支持
- **动态学习率**: 自适应学习率调整

### 推理优化
- **模型量化**: 减小模型大小
- **ONNX转换**: 跨平台部署
- **批量推理**: 提高吞吐量
- **模型缓存**: 减少加载时间

## 📈 监控和可视化

### TensorBoard监控
- 训练/验证损失曲线
- 学习率变化曲线
- 梯度分布直方图
- 模型参数可视化

### 日志系统
- 多级日志记录（DEBUG、INFO、WARNING、ERROR）
- 实验日志自动管理
- 指标CSV文件导出
- 错误追踪和调试

## 🔧 扩展和定制

### 添加新模型
1. 在`model/model_def.py`中定义新模型类
2. 在`create_model`函数中添加创建逻辑
3. 更新配置文件添加新模型参数

### 添加新数据处理
1. 在`data/data_processor.py`中扩展处理方法
2. 更新`TextDataset`类支持新数据格式
3. 添加相应的配置参数

### 添加新评估指标
1. 在`eval/eval_utils.py`中定义新指标函数
2. 在`evaluator.py`中集成新指标
3. 更新可视化代码显示新指标

## 📝 最佳实践

### 训练建议
1. **数据质量**: 确保训练数据质量和标注一致性
2. **超参调优**: 使用验证集进行超参数搜索
3. **正则化**: 适当使用Dropout和权重衰减
4. **监控训练**: 实时监控训练过程，及时调整

### 部署建议
1. **模型优化**: 生产环境使用优化后的模型
2. **缓存策略**: 合理使用模型和结果缓存
3. **异常处理**: 完善的错误处理和降级机制
4. **监控告警**: 建立完整的监控和告警体系

## 🤝 贡献指南

1. Fork项目仓库
2. 创建特性分支
3. 提交更改并写好提交信息
4. 推送到分支
5. 创建Pull Request

## 📄 许可证

本项目采用MIT许可证，详见LICENSE文件。