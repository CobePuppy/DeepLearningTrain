# 六维情绪分析系统使用指南

## 🎯 系统概述

本系统已从传统的二分类情感分析（正面/负面）升级为**六维情绪分类系统**，能够识别更加细粒度的情绪状态：

### 📊 六维情绪类别

| ID | 中文名称 | 英文名称 | 情绪描述 | 应用场景 |
|----|----------|----------|----------|----------|
| 0 | 愉悦 | Joy | 积极、快乐、满足的情绪 | 正面评价、成功体验、美好回忆 |
| 1 | 平淡 | Neutral | 中性、平静、无明显情感倾向 | 客观描述、日常叙述、中性评论 |
| 2 | 痛苦 | Sadness | 悲伤、失落、痛苦的情绪 | 失败经历、失去体验、挫折感受 |
| 3 | 愤慨 | Anger | 愤怒、不满、气愤的情绪 | 不公待遇、违法行为、道德愤慨 |
| 4 | 害怕 | Fear | 恐惧、焦虑、担忧的情绪 | 未知风险、威胁感知、不安全感 |
| 5 | 决绝 | Determination | 坚定、决断、不屈的情绪 | 决心表达、意志坚定、目标导向 |

## 🚀 快速开始

### 1. 使用示例数据进行训练

```bash
# 使用六维情绪示例数据进行训练
python run.py process --data_path data/raw/emotion_dataset/sample_train.csv

# 训练BERT模型进行六维情绪分类
python run.py train --model_type bert --experiment_name emotion_bert_6d --num_epochs 10
```

### 2. 进行六维情绪预测

```bash
# 预测单条文本的情绪
python run.py predict --text "这部电影太棒了，我从来没有看过这么精彩的作品！" --model_path experiments/emotion_bert_6d_xxx/best_model.pth

# 预测不同情绪的文本示例
python run.py predict --text "今天天气不错，没什么特别的" --model_path experiments/emotion_bert_6d_xxx/best_model.pth
python run.py predict --text "失去了最珍贵的人，心里空洞得让人窒息" --model_path experiments/emotion_bert_6d_xxx/best_model.pth
python run.py predict --text "这种不公平的待遇让我感到愤怒" --model_path experiments/emotion_bert_6d_xxx/best_model.pth
python run.py predict --text "黑暗中的声音让我感到恐惧" --model_path experiments/emotion_bert_6d_xxx/best_model.pth
python run.py predict --text "无论多么困难，我都要坚持到底" --model_path experiments/emotion_bert_6d_xxx/best_model.pth
```

### 3. 预测结果示例

```
========================================================== 
📊 六维情绪分析结果
==========================================================
📝 输入文本: 这部电影太棒了，我从来没有看过这么精彩的作品！
🎯 预测情绪: 愉悦 (Joy)
🎲 置信度: 高 (0.892)

📈 各情绪概率分布:
------------------------------
愉悦   : 0.892 █████████████████▊
平淡   : 0.045 ▉
痛苦   : 0.012 ▎
愤慨   : 0.023 ▍
害怕   : 0.008 ▏
决绝   : 0.020 ▍
==========================================================
```

## 📋 数据格式要求

### CSV文件格式
```csv
text,label
这部电影太棒了！,0
工作很平常，按部就班,1
失去最珍贵的人，心里空洞,2
这种不公平让我愤怒,3
黑暗中的声音让我恐惧,4
无论多困难都要坚持,5
```

### 标签对应关系
- **数字标签**: 0, 1, 2, 3, 4, 5
- **中文标签**: 愉悦, 平淡, 痛苦, 愤慨, 害怕, 决绝

系统会自动识别和转换两种标签格式。

## 🎨 应用场景

### 1. 社交媒体情绪监控
```python
# 监控社交媒体上的情绪变化
texts = [
    "今天收到了offer，太开心了！",           # 愉悦
    "又是平常的一天",                      # 平淡  
    "项目失败了，心情很低落",               # 痛苦
    "这个政策太不合理了，很生气",           # 愤慨
    "担心明天的面试",                      # 害怕
    "不管多难，我都会坚持下去"             # 决绝
]
```

### 2. 客户反馈分析
```python
# 分析客户评价的情绪倾向
customer_feedback = [
    "产品质量超出预期，非常满意！",         # 愉悦
    "功能还行，没什么特别的",               # 平淡
    "买到假货，非常失望",                   # 痛苦  
    "客服态度恶劣，强烈不满",               # 愤慨
    "担心产品质量问题",                     # 害怕
    "一定要投诉到底"                       # 决绝
]
```

### 3. 心理健康评估
```python
# 分析文本中的心理状态
psychological_texts = [
    "最近心情很好，对未来充满期待",         # 愉悦
    "情绪比较稳定，没什么波动",             # 平淡
    "感觉很绝望，不知道怎么办",             # 痛苦
    "对现状很不满，想要改变",               # 愤慨  
    "总是担心各种事情",                     # 害怕
    "决定要改变自己的生活"                 # 决绝
]
```

## 🔧 高级配置

### 1. 调整模型配置
```python
# 在config.py中修改模型参数
BERT_CONFIG = {
    "num_labels": 6,                    # 六维分类
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1
}

LSTM_CONFIG = {
    "num_classes": 6,                   # 六维分类
    "hidden_dim": 256,
    "num_layers": 2
}

TEXTCNN_CONFIG = {
    "num_classes": 6,                   # 六维分类
    "num_filters": 100,
    "filter_sizes": [3, 4, 5]
}
```

### 2. 自定义情绪标签
```python
# 如果需要自定义情绪类别，修改config.py中的映射
EMOTION_LABELS = {
    0: "快乐",
    1: "平静", 
    2: "悲伤",
    3: "愤怒",
    4: "恐惧",
    5: "坚定"
}
```

### 3. 训练参数优化
```bash
# 针对六维分类的训练参数建议
python run.py train \
    --model_type bert \
    --experiment_name emotion_6d \
    --num_epochs 20 \
    --batch_size 16 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_steps 500
```

## 📊 性能评估

### 评估指标
六维情绪分类的评估会使用以下指标：

1. **整体准确率**: 所有类别的平均准确率
2. **各类别精确率**: 每个情绪类别的预测精确度
3. **各类别召回率**: 每个情绪类别的识别完整度
4. **F1分数**: 精确率和召回率的调和平均
5. **混淆矩阵**: 六维情绪之间的混淆情况

### 期望性能
| 模型 | 整体准确率 | 平均F1 | 训练时间 | 推理速度 |
|------|------------|--------|----------|----------|
| BERT | 85-90% | 0.83-0.88 | 3-4小时 | 60ms |
| LSTM | 78-83% | 0.76-0.81 | 45分钟 | 15ms |
| TextCNN | 75-80% | 0.73-0.78 | 20分钟 | 8ms |

## 🔍 常见问题

### Q: 如何处理类别不平衡问题？
```python
# 可以在训练时使用类别权重
from sklearn.utils.class_weight import compute_class_weight

# 计算类别权重
class_weights = compute_class_weight(
    'balanced', 
    classes=np.unique(labels), 
    y=labels
)
```

### Q: 如何提升某个特定情绪的识别准确率？
```python
# 1. 增加该情绪的训练样本
# 2. 使用数据增强技术
# 3. 调整损失函数权重
# 4. 使用焦点损失(Focal Loss)
```

### Q: 如何处理边界情绪（如愉悦和决绝的混合）？
```python
# 1. 引入情绪强度概念
# 2. 使用多标签分类
# 3. 设置置信度阈值
# 4. 人工标注验证边界情况
```

## 🚀 未来扩展

### 1. 情绪强度识别
```python
# 扩展为情绪+强度的二维分类
EMOTION_INTENSITY = {
    "愉悦": ["微笑", "高兴", "狂欢"],
    "痛苦": ["失落", "悲伤", "绝望"],
    # ...
}
```

### 2. 多情绪并存
```python
# 支持一段文本包含多种情绪
multi_emotion_result = {
    "primary_emotion": "愉悦",
    "secondary_emotion": "决绝", 
    "emotion_mix": {"愉悦": 0.6, "决绝": 0.4}
}
```

### 3. 情绪变化趋势
```python
# 分析情绪在时间序列上的变化
emotion_timeline = [
    {"time": "2024-01-01", "emotion": "愉悦", "score": 0.8},
    {"time": "2024-01-02", "emotion": "平淡", "score": 0.5},
    {"time": "2024-01-03", "emotion": "痛苦", "score": 0.7}
]
```

---

**六维情绪分析系统让文本理解更加细腻和准确，为情感计算和人工智能应用提供更丰富的情绪信息！** 🎉