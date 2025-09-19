# 深度学习情感分析项目快速使用指南

## 🚀 项目介绍

这是一个基于深度学习的中文情感分析项目，支持BERT、LSTM、TextCNN三种模型架构。项目完整实现了从数据处理到模型部署的全流程，适合学习深度学习和NLP技术，也可直接用于生产环境。

## 📦 项目特点

### ✨ 核心特性
- **多模型支持**: BERT、LSTM、TextCNN三种深度学习架构
- **完整流程**: 数据处理→训练→评估→部署全链路
- **实验管理**: 自动实验目录管理，训练结果可追溯
- **配置驱动**: 统一配置管理，支持多环境部署
- **生产就绪**: FastAPI服务，支持单文本和批量预测

### 🎯 适用场景
- 产品评论情感分析
- 社交媒体情感监测
- 客户反馈自动分类
- 文本情感倾向识别

## 🛠️ 环境准备

### 系统要求
- Python 3.8+
- CUDA 11.0+ (GPU训练，可选)
- 8GB+ RAM (推荐16GB)

### 依赖安装
```bash
# 克隆项目
git clone <项目地址>
cd sentiment_analysis

# 安装依赖
pip install -r requirements.txt

# 或使用conda环境
conda env create -f environment.yml
conda activate sentiment_analysis
```

### GPU环境配置 (可选)
```bash
# 安装CUDA版本的PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 📊 数据准备

### 数据格式
项目支持CSV格式的情感分析数据，标准格式如下：

```csv
text,label
这部电影真的很好看,1
服务态度很差,0
价格合理，质量不错,1
```

### 数据要求
- `text`: 待分析的文本内容
- `label`: 情感标签 (0=负面, 1=正面)
- 编码格式: UTF-8
- 建议训练数据量: 10K+样本

### 数据预处理
```bash
# 处理原始数据
python run.py process --data_path data/raw/train.csv
```

## 🏃‍♂️ 快速开始

### 1. 基础配置检查
```bash
# 检查环境配置
python -c "import torch; print('PyTorch版本:', torch.__version__)"
python -c "import torch; print('CUDA可用:', torch.cuda.is_available())"
```

### 2. 数据处理
```bash
# 处理训练数据
python run.py process --data_path data/raw/train.csv --output_path data/processed/
```

### 3. 模型训练

#### BERT模型训练 (推荐)
```bash
# 高精度，适合小数据集
python run.py train --model_type bert --experiment_name bert_sentiment --num_epochs 10
```

#### LSTM模型训练
```bash  
# 平衡性能和效率
python run.py train --model_type lstm --experiment_name lstm_sentiment --num_epochs 20
```

#### TextCNN模型训练
```bash
# 快速训练，适合大数据集
python run.py train --model_type textcnn --experiment_name textcnn_sentiment --num_epochs 15
```

### 4. 模型评估
```bash
# 在测试集上评估模型
python run.py eval --model_path experiments/bert_sentiment_20240101_120000/best_model.pth
```

### 5. 单文本预测
```bash
# 预测单条文本情感
python run.py predict --text "这个产品质量很好，值得推荐" --model_path experiments/bert_sentiment_20240101_120000/best_model.pth
```

### 6. 启动API服务
```bash
# 启动Web API服务
python run.py api --model_path experiments/bert_sentiment_20240101_120000/best_model.pth --port 8000
```

## 📋 详细使用说明

### 训练参数配置

#### 基础训练参数
```bash
python run.py train \
    --model_type bert \                 # 模型类型: bert/lstm/textcnn
    --experiment_name my_experiment \   # 实验名称
    --num_epochs 20 \                   # 训练轮数
    --batch_size 32 \                   # 批次大小
    --learning_rate 2e-5 \              # 学习率
    --device cuda:0                     # 训练设备
```

#### 高级训练参数
```bash
python run.py train \
    --model_type bert \
    --experiment_name advanced_bert \
    --num_epochs 30 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --weight_decay 0.01 \               # 权重衰减
    --warmup_steps 500 \                # 学习率预热
    --max_grad_norm 1.0 \               # 梯度裁剪
    --freeze_bert \                     # 冻结BERT参数
    --resume_from experiments/xxx/last_checkpoint.pth  # 恢复训练
```

### 评估指标说明

训练完成后，系统会自动生成以下评估结果：

#### 分类指标
- **准确率 (Accuracy)**: 预测正确的样本比例
- **精确率 (Precision)**: 正类预测中实际为正类的比例
- **召回率 (Recall)**: 实际正类中被正确预测的比例
- **F1分数 (F1-Score)**: 精确率和召回率的调和平均数

#### 可视化结果
- `loss_curve.png`: 训练和验证损失曲线
- `metrics_curve.png`: 各项指标变化曲线
- `confusion_matrix.png`: 混淆矩阵热力图

### API使用说明

启动API服务后，可通过以下方式调用：

#### 单文本预测
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "这部电影真的很棒！"}'
```

响应格式：
```json
{
    "prediction": 1,
    "probability": 0.95,
    "sentiment": "正面",
    "confidence": "高"
}
```

#### 批量预测
```bash
curl -X POST "http://localhost:8000/batch_predict" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["很好的产品", "服务很差", "价格合理"]}'
```

## 🔧 配置文件说明

### 主配置文件 (`config/config.py`)

#### 路径配置
```python
# 数据路径
DATA_DIR = "data"
RAW_DATA_DIR = DATA_DIR / "raw"           # 原始数据
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # 处理后数据

# 模型路径  
MODEL_DIR = "models"
PRETRAINED_DIR = MODEL_DIR / "pretrained"  # 预训练模型
SAVED_MODELS_DIR = MODEL_DIR / "saved"     # 训练保存的模型
```

#### 训练配置
```python
# 基础参数
BATCH_SIZE = 32          # 批次大小
NUM_EPOCHS = 20          # 训练轮数
LEARNING_RATE = 2e-5     # 学习率
WEIGHT_DECAY = 0.01      # 权重衰减

# 设备配置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4          # 数据加载器工作进程数
```

#### 模型配置
```python
# BERT配置
BERT_CONFIG = {
    "model_name": "bert-base-chinese",
    "num_labels": 2,
    "hidden_dropout_prob": 0.1,
    "freeze_bert": False
}

# LSTM配置
LSTM_CONFIG = {
    "vocab_size": 50000,
    "embedding_dim": 300,
    "hidden_dim": 256,
    "num_layers": 2,
    "bidirectional": True,
    "dropout": 0.5
}
```

## 📈 性能优化建议

### 训练优化
1. **GPU利用率**: 监控GPU使用率，调整batch_size
2. **混合精度**: 使用`--fp16`启用混合精度训练
3. **梯度累积**: 大模型训练时使用梯度累积
4. **数据并行**: 多GPU训练使用DataParallel

### 内存优化
```python
# 启用混合精度训练
python run.py train --model_type bert --fp16

# 调整批次大小
python run.py train --model_type bert --batch_size 16

# 梯度累积 (等效batch_size = batch_size * accumulation_steps)
python run.py train --model_type bert --batch_size 8 --accumulation_steps 4
```

### 推理优化
```python
# 模型量化
python run.py optimize --model_path xxx --method quantization

# ONNX转换
python run.py optimize --model_path xxx --method onnx
```

## 🐛 常见问题解决

### 训练相关

#### Q: CUDA内存不足
```
A: 1. 减少batch_size
   2. 启用混合精度训练 --fp16
   3. 使用梯度累积
   4. 降低模型参数 (如freeze_bert)
```

#### Q: 训练速度慢
```
A: 1. 检查GPU利用率
   2. 增加num_workers
   3. 使用SSD存储数据
   4. 启用混合精度训练
```

#### Q: 模型过拟合
```
A: 1. 增加数据量
   2. 调整正则化参数
   3. 使用早期停止
   4. 增加dropout概率
```

### 部署相关

#### Q: API响应慢
```
A: 1. 模型量化
   2. 批量推理
   3. 模型缓存
   4. 异步处理
```

#### Q: 内存占用高
```
A: 1. 模型量化
   2. 降低模型精度
   3. 清理无用变量
   4. 使用CPU推理
```

## 📝 实验记录

### 实验目录结构
```
experiments/
└── {experiment_name}_{timestamp}/
    ├── config.yaml              # 实验配置
    ├── best_model.pth          # 最佳模型
    ├── training_log.txt        # 训练日志
    ├── metrics.csv             # 指标记录
    └── plots/                  # 可视化结果
```

### 实验对比
| 模型 | 准确率 | F1分数 | 训练时间 | 推理速度 |
|------|--------|--------|----------|----------|
| BERT | 0.92 | 0.91 | 2小时 | 50ms |
| LSTM | 0.87 | 0.86 | 30分钟 | 10ms |
| TextCNN | 0.84 | 0.83 | 15分钟 | 5ms |

## 🎓 学习建议

### 初学者路径
1. 理解项目结构和配置
2. 使用TextCNN模型快速入门
3. 尝试不同的超参数设置
4. 学习训练过程监控

### 进阶学习
1. 深入理解BERT模型原理
2. 尝试模型集成方法
3. 学习部署和优化技术
4. 扩展到多分类任务

### 实践项目
1. 收集自己的数据集
2. 尝试不同的数据增强方法
3. 实现在线学习功能
4. 构建完整的情感分析系统

## 🤝 社区和支持

- **问题反馈**: 提交Issue描述问题
- **功能建议**: 提交Feature Request
- **代码贡献**: 提交Pull Request
- **技术讨论**: 参与Discussion

## 📚 参考资料

### 学术论文
- BERT: Pre-training of Deep Bidirectional Transformers
- Convolutional Neural Networks for Sentence Classification
- Long Short-Term Memory Networks

### 技术博客
- [深度学习中的注意力机制](link)
- [BERT模型详解与实践](link)
- [情感分析数据集构建指南](link)

---

**祝您使用愉快！如有问题，欢迎提Issue交流。** 🎉