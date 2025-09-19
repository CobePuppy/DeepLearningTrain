# 深度学习六维情绪分析项目

基于深度学习的中文文本情绪分析系统，支持BERT、LSTM、TextCNN等多种模型架构。

## 🎯 核心特性

### 六维情绪分类
项目已升级为**六维情绪分类系统**，能够识别更加细粒度的情绪状态：

| 情绪类别 | 中文名称 | 英文名称 | 情绪描述 |
|----------|----------|----------|----------|
| 0 | 愉悦 | Joy | 积极、快乐、满足的情绪 |
| 1 | 平淡 | Neutral | 中性、平静、无明显情感倾向 |
| 2 | 痛苦 | Sadness | 悲伤、失落、痛苦的情绪 |
| 3 | 愤慨 | Anger | 愤怒、不满、气愤的情绪 |
| 4 | 害怕 | Fear | 恐惧、焦虑、担忧的情绪 |
| 5 | 决绝 | Determination | 坚定、决断、不屈的情绪 |

## 项目结构

```
sentiment_analysis/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖包
├── .gitignore                  # Git忽略文件
├── config.py                   # 全局配置文件
├── run.py                      # 项目主入口
│
├── data/                       # 数据处理模块
│   ├── raw/                    # 原始数据
│   │   └── chnsenticorp/       # 中文电商评论数据集
│   ├── processed/              # 处理后数据
│   └── data_processor.py       # 数据处理核心逻辑
│
├── model/                      # 模型定义模块
│   ├── model_def.py           # 模型结构定义
│   └── model_utils.py         # 模型工具函数
│
├── train/                      # 训练模块
│   ├── trainer.py             # 训练器核心逻辑
│   └── train_utils.py         # 训练工具函数
│
├── eval/                       # 评估模块（待实现）
│   ├── evaluator.py           # 评估器
│   └── eval_utils.py          # 评估工具
│
├── deploy/                     # 部署模块（待实现） 
│   ├── api.py                 # FastAPI服务
│   └── deploy_utils.py        # 部署工具
│
├── utils/                      # 通用工具模块
│   ├── logger.py              # 日志配置
│   ├── data_aug.py            # 数据增强
│   └── path_utils.py          # 路径工具
│
└── experiments/                # 实验记录（自动生成）
    └── 20241001_bert_base_chinese/
        ├── model_weights/      # 模型权重
        ├── logs/              # 训练日志
        └── results/           # 评估结果
```

## 主要特性

### 🤖 多模型支持
- **BERT**: 基于预训练的中文BERT模型
- **LSTM**: 双向LSTM文本分类
- **TextCNN**: 卷积神经网络文本分类
- **模型集成**: 支持多模型集成预测

### 📊 数据处理
- 中文文本清洗和预处理
- 自动分词（jieba）
- 数据增强（同义词替换、随机插入等）
- 支持多种数据格式（CSV、JSON、TXT）

### 🎯 训练功能
- 混合精度训练（AMP）
- 早停机制
- 学习率调度（线性、余弦退火等）
- 梯度裁剪
- Tensorboard可视化

### 📈 评估与分析
- 多种评估指标（准确率、精确率、召回率、F1）
- 混淆矩阵可视化
- 错误样本分析
- 模型性能对比

### 🚀 部署支持
- FastAPI REST API服务
- 批量预测
- 模型推理优化

## 环境配置

### 系统要求
- Python 3.7+
- CUDA 10.2+ (GPU训练，可选)

### 安装依赖

```bash
# 克隆项目
git clone <repository_url>
cd sentiment_analysis

# 安装依赖
pip install -r requirements.txt

# 或使用conda
conda env create -f environment.yml
conda activate sentiment_analysis
```

### 主要依赖包
- **深度学习**: torch, transformers, datasets
- **中文处理**: jieba, opencc-python-reimplemented  
- **数据处理**: pandas, numpy, scikit-learn
- **可视化**: matplotlib, seaborn, plotly
- **API服务**: fastapi, uvicorn
- **其他**: tqdm, pyyaml, tensorboard

## 快速开始

### 1. 准备数据

将你的数据放在 `data/raw/` 目录下，支持以下格式：

**CSV格式示例：**
```csv
text,label
这个产品质量很好,1
服务态度太差了,0
```

**TXT格式示例（制表符分隔）：**
```
1	这个产品质量很好
0	服务态度太差了
```

### 2. 数据处理

```bash
# 处理数据
python run.py process --data_file data/raw/chnsenticorp/train.csv

# 重新处理数据
python run.py process --data_file data/raw/chnsenticorp/train.csv --reprocess
```

### 3. 模型训练

```bash
# 训练BERT模型
python run.py train --model_type bert --num_epochs 10

# 训练LSTM模型
python run.py train --model_type lstm --num_epochs 20

# 自定义实验名称
python run.py train --model_type bert --experiment_name my_bert_experiment

# 恢复训练
python run.py train --resume_from experiments/20241001_bert/checkpoints/checkpoint.pth
```

### 4. 模型评估

```bash
# 评估测试集
python run.py eval --model_path experiments/20241001_bert --eval_split test

# 评估验证集
python run.py eval --model_path experiments/20241001_bert --eval_split val
```

### 5. 文本预测

```bash
# 单文本预测
python run.py predict --model_path experiments/20241001_bert --text "这个产品质量很好"
```

### 6. 启动API服务

```bash
# 启动API服务
python run.py api --model_path experiments/20241001_bert --host 0.0.0.0 --port 8000
```

## 配置说明

项目配置集中在 `config.py` 文件中，主要配置项包括：

### 模型配置
```python
# 模型类型
MODEL_TYPE = "bert"

# BERT配置
PRETRAINED_MODEL_NAME = "bert-base-chinese"
BERT_CONFIG = {
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1,
    "num_labels": 2
}
```

### 训练配置
```python
# 基础训练参数
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 10
WARMUP_STEPS = 1000

# 早停配置
EARLY_STOPPING = {
    "patience": 3,
    "min_delta": 0.001,
    "monitor": "val_f1"
}
```

### 数据配置
```python
# 数据文件配置
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

# 文本处理
MAX_LENGTH = 512
MIN_LENGTH = 5
```

## 实验管理

项目会自动为每次训练创建实验目录，包含：

- **模型权重**: `model_weights/best_model.pth`
- **训练日志**: `logs/train.log`, `logs/eval.log`
- **配置记录**: `config_record.yaml`
- **评估结果**: `results/test_results.json`
- **Tensorboard日志**: `tensorboard/`

### 实验目录命名规则
```
experiments/YYYYMMDD_HHMMSS_model_type_pretrained_model/
```

例如：`experiments/20241001_143022_bert_bert-base-chinese/`

## 性能优化

### 训练优化
- **混合精度训练**: 减少显存占用，加速训练
- **梯度累积**: 处理大批次数据
- **多GPU训练**: 支持数据并行
- **动态填充**: 减少无效计算

### 推理优化
- **模型量化**: 减少模型大小
- **JIT编译**: 加速推理
- **批量预测**: 提高吞吐量

## API文档

启动API服务后，可访问：
- **API文档**: `http://localhost:8000/docs`
- **交互式文档**: `http://localhost:8000/redoc`

### API接口示例

```python
import requests

# 单文本预测
response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "这个产品质量很好"}
)
print(response.json())

# 批量预测
response = requests.post(
    "http://localhost:8000/predict_batch",
    json={"texts": ["产品不错", "服务很差"]}
)
print(response.json())
```

## 扩展开发

### 添加新模型
1. 在 `model/model_def.py` 中定义新模型类
2. 在 `create_model()` 函数中添加模型创建逻辑
3. 更新配置文件中的模型配置

### 添加新的数据增强方法
1. 在 `utils/data_aug.py` 中实现新方法
2. 在 `TextAugmenter` 类中添加调用逻辑

### 自定义评估指标
1. 在 `eval/eval_utils.py` 中实现新指标
2. 在训练器中集成新指标

## 故障排除

### 常见问题

**1. CUDA内存不足**
```bash
# 减小批次大小
python run.py train --batch_size 16

# 使用混合精度训练
# 在config.py中设置 USE_AMP = True
```

**2. 模型加载失败**
```bash
# 检查模型路径
python run.py eval --model_path experiments/your_experiment --model_name best_model
```

**3. 数据格式错误**
- 确保CSV文件有正确的列名（text, label）
- 检查文本编码（推荐UTF-8）
- 验证标签格式（0/1 或 字符串）

### 性能调优建议

1. **数据预处理**: 预处理后缓存数据可大幅加速训练
2. **模型选择**: 根据数据量选择合适模型（小数据集用LSTM，大数据集用BERT）
3. **超参数调优**: 使用验证集选择最优学习率和批次大小
4. **硬件配置**: GPU显存≥8GB推荐，CPU≥8核心

## 更新日志

### v1.0.0 (2024-10-01)
- ✅ 完成基础项目架构
- ✅ 实现BERT、LSTM、TextCNN模型
- ✅ 完成数据处理和训练流程
- ✅ 添加实验管理和日志记录
- ✅ 支持多种数据增强方法

### 计划中的功能
- 🔄 完善评估模块
- 🔄 实现FastAPI部署
- 🔄 添加模型解释性分析
- 🔄 支持更多预训练模型
- 🔄 集成更多评估指标

## 参与贡献

欢迎提交Issue和Pull Request来帮助改进项目！

### 贡献指南
1. Fork 本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开Pull Request

## 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 致谢

- [Transformers](https://github.com/huggingface/transformers) - Hugging Face的预训练模型库
- [Jieba](https://github.com/fxsjy/jieba) - 中文分词工具
- [FastAPI](https://fastapi.tiangolo.com/) - 现代Python Web框架

## 联系方式

如有问题或建议，请通过以下方式联系：
- 📧 Email: your.email@example.com  
- 💬 微信: your_wechat_id
- 🐙 GitHub: [your_github_username](https://github.com/your_github_username)

---

**Happy Coding! 🚀**