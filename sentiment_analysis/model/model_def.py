"""
模型定义模块
包含BERT、LSTM、TextCNN等模型结构定义
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertConfig, AutoModel, AutoConfig
from typing import Dict, Optional, Tuple, Any
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class BertForSentimentClassification(nn.Module):
    """基于BERT的情感分类模型"""
    
    def __init__(
        self,
        model_name: str = None,
        num_classes: int = 2,
        dropout: float = 0.1,
        hidden_size: int = None,
        freeze_bert: bool = False
    ):
        super(BertForSentimentClassification, self).__init__()
        
        if model_name is None:
            model_name = config.PRETRAINED_MODEL_NAME
        
        self.num_classes = num_classes
        self.model_name = model_name
        
        # 加载BERT模型
        try:
            self.bert = AutoModel.from_pretrained(model_name)
            bert_config = self.bert.config
            self.hidden_size = bert_config.hidden_size if hidden_size is None else hidden_size
        except Exception as e:
            logger.error(f"无法加载预训练模型 {model_name}: {e}")
            # 使用默认配置
            bert_config = BertConfig(
                vocab_size=21128,
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072
            )
            self.bert = BertModel(bert_config)
            self.hidden_size = 768
        
        # 是否冻结BERT参数
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            logger.info("BERT参数已冻结")
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 分类头
        self.classifier = nn.Linear(self.hidden_size, num_classes)
        
        # 初始化分类头权重
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        """
        前向传播
        
        Args:
            input_ids: 输入token ids
            attention_mask: 注意力掩码
            token_type_ids: token类型ids
            labels: 标签（训练时使用）
        
        Returns:
            模型输出
        """
        # BERT编码
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # 获取[CLS]标记的表示
        pooled_output = outputs.pooler_output
        
        # Dropout
        pooled_output = self.dropout(pooled_output)
        
        # 分类
        logits = self.classifier(pooled_output)
        
        output = {"logits": logits}
        
        # 计算损失（如果提供了标签）
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            output["loss"] = loss
        
        return output
    
    def get_embeddings(self, input_ids, attention_mask=None):
        """获取文本嵌入表示"""
        with torch.no_grad():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.pooler_output


class LSTMSentimentClassifier(nn.Module):
    """基于LSTM的情感分类模型"""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        padding_idx: int = 0
    ):
        super(LSTMSentimentClassifier, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_classes = num_classes
        
        # 词嵌入层
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        
        # LSTM层
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 计算LSTM输出维度
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 分类层
        self.fc = nn.Linear(lstm_output_dim, num_classes)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        # 初始化嵌入层
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        
        # 初始化LSTM权重
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # 初始化全连接层
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        前向传播
        
        Args:
            input_ids: 输入序列
            attention_mask: 注意力掩码（用于确定序列真实长度）
            labels: 标签
        
        Returns:
            模型输出
        """
        batch_size, seq_len = input_ids.size()
        
        # 词嵌入
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embedding_dim]
        
        # LSTM编码
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # 使用最后一个时间步的输出（双向时连接前向和后向）
        if self.bidirectional:
            # 取最后一层的前向和后向隐状态
            forward_hidden = hidden[-2]  # 前向最后一层
            backward_hidden = hidden[-1]  # 后向最后一层
            final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            final_hidden = hidden[-1]  # 最后一层的隐状态
        
        # Dropout
        final_hidden = self.dropout(final_hidden)
        
        # 分类
        logits = self.fc(final_hidden)
        
        output = {"logits": logits}
        
        # 计算损失
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            output["loss"] = loss
        
        return output


class TextCNNSentimentClassifier(nn.Module):
    """基于TextCNN的情感分类模型"""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        num_filters: int = 100,
        filter_sizes: list = None,
        num_classes: int = 2,
        dropout: float = 0.3,
        padding_idx: int = 0
    ):
        super(TextCNNSentimentClassifier, self).__init__()
        
        if filter_sizes is None:
            filter_sizes = [3, 4, 5]
        
        self.num_classes = num_classes
        self.filter_sizes = filter_sizes
        self.num_filters = num_filters
        
        # 词嵌入层
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        
        # 卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim))
            for k in filter_sizes
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 分类层
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        # 初始化嵌入层
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        
        # 初始化卷积层
        for conv in self.convs:
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)
        
        # 初始化全连接层
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        前向传播
        
        Args:
            input_ids: 输入序列
            attention_mask: 注意力掩码
            labels: 标签
        
        Returns:
            模型输出
        """
        # 词嵌入
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embedding_dim]
        
        # 添加通道维度用于卷积
        embedded = embedded.unsqueeze(1)  # [batch_size, 1, seq_len, embedding_dim]
        
        # 卷积和池化
        conv_outputs = []
        for conv in self.convs:
            # 卷积
            conv_out = F.relu(conv(embedded))  # [batch_size, num_filters, conv_seq_len, 1]
            conv_out = conv_out.squeeze(3)  # [batch_size, num_filters, conv_seq_len]
            
            # 最大池化
            pooled = F.max_pool1d(conv_out, conv_out.size(2))  # [batch_size, num_filters, 1]
            pooled = pooled.squeeze(2)  # [batch_size, num_filters]
            
            conv_outputs.append(pooled)
        
        # 连接所有卷积输出
        concatenated = torch.cat(conv_outputs, dim=1)  # [batch_size, len(filter_sizes) * num_filters]
        
        # Dropout
        concatenated = self.dropout(concatenated)
        
        # 分类
        logits = self.fc(concatenated)
        
        output = {"logits": logits}
        
        # 计算损失
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            output["loss"] = loss
        
        return output


class MultiModelEnsemble(nn.Module):
    """多模型集成"""
    
    def __init__(self, models: list, weights: Optional[list] = None):
        super(MultiModelEnsemble, self).__init__()
        
        self.models = nn.ModuleList(models)
        
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        
        self.weights = nn.Parameter(torch.tensor(weights, dtype=torch.float32))
        
        # 确保所有模型的类别数相同
        num_classes_list = [model.num_classes for model in models]
        assert all(nc == num_classes_list[0] for nc in num_classes_list), \
            "所有模型的类别数必须相同"
        
        self.num_classes = num_classes_list[0]
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        前向传播
        
        Args:
            input_ids: 输入
            attention_mask: 注意力掩码
            labels: 标签
        
        Returns:
            集成后的输出
        """
        logits_list = []
        
        for model in self.models:
            with torch.no_grad():
                output = model(input_ids, attention_mask)
                logits_list.append(output["logits"])
        
        # 权重平均
        weights_normalized = F.softmax(self.weights, dim=0)
        weighted_logits = sum(w * logits for w, logits in zip(weights_normalized, logits_list))
        
        output = {"logits": weighted_logits}
        
        # 计算损失
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(weighted_logits, labels)
            output["loss"] = loss
        
        return output


def create_model(model_type: str = None, model_config: Dict[str, Any] = None) -> nn.Module:
    """
    模型创建工厂函数
    ================
    
    这是项目的核心函数之一，负责根据指定的模型类型和配置参数创建深度学习模型实例。
    支持创建三种不同架构的情感分析模型，每种模型都有其独特的优势和适用场景。
    
    支持的模型类型：
    1. BERT - 基于Transformer的预训练模型
       优势：强大的语言理解能力，适合复杂文本分析
       适用：高精度要求的任务，有充足计算资源的环境
    
    2. LSTM - 长短期记忆网络
       优势：能够捕捉序列中的长期依赖关系
       适用：中等规模数据，对训练时间有要求的场景
    
    3. TextCNN - 文本卷积神经网络
       优势：训练速度快，能够提取局部特征
       适用：快速原型验证，大规模数据处理
    
    功能特性：
    - 配置参数自动合并和覆盖
    - 模型参数统计和日志记录
    - 支持细粒度的模型定制
    - 统一的模型接口返回
    
    Args:
        model_type: 模型类型字符串 ('bert'/'lstm'/'textcnn')
                   如果为None，则使用配置文件中的默认类型
        model_config: 额外的模型配置参数字典
                     用于覆盖默认配置或提供特定参数
    
    Returns:
        配置完成的PyTorch模型实例，可直接用于训练和推理
        
    Raises:
        ValueError: 当指定的模型类型不被支持时抛出
    """
    # 1. 参数初始化和默认值处理
    if model_type is None:
        model_type = config.MODEL_TYPE.lower()
    
    if model_config is None:
        model_config = {}
    
    logger.info(f"创建模型: {model_type}")
    
    # 2. 根据模型类型创建相应的模型实例
    if model_type == "bert":
        # BERT模型创建 - 基于预训练的Transformer模型
        bert_config = config.BERT_CONFIG.copy()      # 获取默认BERT配置
        bert_config.update(model_config)             # 用自定义配置覆盖默认配置
        
        model = BertForSentimentClassification(
            model_name=bert_config.get("model_name", config.PRETRAINED_MODEL_NAME),
            num_classes=bert_config.get("num_labels", 2),
            dropout=bert_config.get("hidden_dropout_prob", 0.1),
            freeze_bert=bert_config.get("freeze_bert", False)  # 是否冻结BERT参数
        )
    
    elif model_type == "lstm":
        # LSTM模型创建 - 基于长短期记忆网络的序列分类
        lstm_config = config.LSTM_CONFIG.copy()      # 获取默认LSTM配置
        lstm_config.update(model_config)             # 用自定义配置覆盖默认配置
        
        model = LSTMSentimentClassifier(
            vocab_size=lstm_config["vocab_size"],           # 词汇表大小
            embedding_dim=lstm_config["embedding_dim"],     # 词嵌入维度
            hidden_dim=lstm_config["hidden_dim"],           # LSTM隐藏层维度
            num_layers=lstm_config["num_layers"],           # LSTM层数
            num_classes=lstm_config["num_classes"],         # 分类类别数
            dropout=lstm_config["dropout"],                 # Dropout概率
            bidirectional=lstm_config["bidirectional"]     # 是否使用双向LSTM
        )
    
    elif model_type == "textcnn":
        # TextCNN模型创建 - 基于卷积神经网络的文本分类
        textcnn_config = config.TEXTCNN_CONFIG.copy() # 获取默认TextCNN配置
        textcnn_config.update(model_config)           # 用自定义配置覆盖默认配置
        
        model = TextCNNSentimentClassifier(
            vocab_size=textcnn_config["vocab_size"],         # 词汇表大小
            embedding_dim=textcnn_config["embedding_dim"],   # 词嵌入维度
            num_filters=textcnn_config["num_filters"],       # 每种卷积核的数量
            filter_sizes=textcnn_config["filter_sizes"],     # 卷积核尺寸列表
            num_classes=textcnn_config["num_classes"],       # 分类类别数
            dropout=textcnn_config["dropout"]                # Dropout概率
        )
    
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    # 3. 模型参数统计和日志记录
    # 计算模型的总参数数量和可训练参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"模型参数统计:")
    logger.info(f"  总参数: {total_params:,}")
    logger.info(f"  可训练参数: {trainable_params:,}")
    logger.info(f"  冻结参数: {total_params - trainable_params:,}")
    
    return model


def test_models():
    """测试模型"""
    batch_size = 4
    seq_len = 128
    vocab_size = 10000
    
    # 测试数据
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    labels = torch.randint(0, 2, (batch_size,))
    
    print("测试模型...")
    
    # 测试LSTM
    print("\n测试LSTM模型:")
    lstm_model = create_model("lstm", {"vocab_size": vocab_size})
    lstm_output = lstm_model(input_ids, attention_mask, labels)
    print(f"LSTM输出形状: {lstm_output['logits'].shape}")
    print(f"LSTM损失: {lstm_output['loss'].item():.4f}")
    
    # 测试TextCNN
    print("\n测试TextCNN模型:")
    textcnn_model = create_model("textcnn", {"vocab_size": vocab_size})
    textcnn_output = textcnn_model(input_ids, attention_mask, labels)
    print(f"TextCNN输出形状: {textcnn_output['logits'].shape}")
    print(f"TextCNN损失: {textcnn_output['loss'].item():.4f}")
    
    # 测试BERT（需要调整输入格式）
    print("\n测试BERT模型:")
    try:
        bert_model = create_model("bert")
        # BERT需要更小的序列长度
        bert_input_ids = input_ids[:, :64]
        bert_attention_mask = attention_mask[:, :64]
        bert_output = bert_model(bert_input_ids, bert_attention_mask, labels)
        print(f"BERT输出形状: {bert_output['logits'].shape}")
        print(f"BERT损失: {bert_output['loss'].item():.4f}")
    except Exception as e:
        print(f"BERT测试跳过: {e}")
    
    print("\n模型测试完成")


if __name__ == "__main__":
    test_models()