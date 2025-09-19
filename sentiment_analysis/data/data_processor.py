"""
数据处理核心模块
=================

这个模块是整个情感分析项目的数据处理中心，负责：

核心功能：
1. 数据加载与解析 - 支持CSV、JSON、TXT等多种格式的数据文件
2. 文本清洗预处理 - 移除特殊字符、规范化文本格式
3. 中文分词处理 - 使用jieba进行中文文本分词
4. 词汇表构建 - 为传统模型（LSTM/TextCNN）构建词汇表
5. 文本编码转换 - 将文本转换为模型可处理的数字序列
6. 数据集划分 - 自动划分训练集、验证集、测试集
7. DataLoader创建 - 生成PyTorch DataLoader用于批量训练
8. 数据持久化 - 保存处理后的数据以加速后续加载

支持的模型类型：
- BERT系列：使用Transformers库的tokenizer进行编码
- LSTM/TextCNN：构建自定义词汇表进行编码

数据流程：
原始文本 -> 清洗 -> 分词 -> 编码 -> 数据集 -> DataLoader -> 模型训练
"""

import os
import re
import pickle
import pandas as pd
import numpy as np
import jieba
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from config import config
from utils.logger import get_logger
from utils.path_utils import ensure_dir

logger = get_logger(__name__)


class TextDataset(Dataset):
    """
    文本数据集类
    ===========
    
    这是一个自定义的PyTorch Dataset类，用于封装文本数据和标签。
    
    功能说明：
    1. 存储文本数据和对应的情感标签
    2. 根据模型类型进行不同的数据编码：
       - BERT模型：使用tokenizer进行编码，包含input_ids和attention_mask
       - 传统模型：直接返回原始文本，由模型内部处理
    3. 支持动态长度截断和填充
    
    参数说明：
    - texts: 文本列表，每个元素是一个待分析的文本
    - labels: 标签列表，0-5分别表示六种情绪（愉悦、平淡、痛苦、愤慨、害怕、决绝）
    - tokenizer: BERT tokenizer，用于文本编码（传统模型为None）
    - max_length: 最大序列长度，超过会截断，不足会填充
    """
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer=None, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        """
        获取单个数据样本
        
        功能说明：
        1. 根据索引获取对应的文本和标签
        2. 根据是否有tokenizer决定编码方式：
           - 有tokenizer（BERT）：进行token化、截断、填充，返回input_ids和attention_mask
           - 无tokenizer（LSTM/TextCNN）：直接返回原始文本，由模型内部词汇表处理
        
        返回格式：
        - BERT: {'input_ids': tensor, 'attention_mask': tensor, 'label': tensor}
        - 传统模型: {'text': str, 'label': tensor}
        """
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        if self.tokenizer:
            # BERT tokenization - 使用预训练tokenizer进行编码
            encoding = self.tokenizer(
                text,
                truncation=True,          # 超长截断
                padding='max_length',     # 填充到固定长度
                max_length=self.max_length,
                return_tensors='pt'       # 返回PyTorch张量
            )
            
            return {
                'input_ids': encoding['input_ids'].flatten(),           # Token IDs
                'attention_mask': encoding['attention_mask'].flatten(), # 注意力掩码
                'label': torch.tensor(label, dtype=torch.long)          # 标签
            }
        else:
            # 传统模型使用 - 返回原始文本供模型内部处理
            return {
                'text': text,
                'label': torch.tensor(label, dtype=torch.long)
            }


class DataProcessor:
    """
    数据处理器 - 数据处理的核心控制类
    ===============================
    
    这是整个数据处理流程的核心控制器，负责协调所有数据处理步骤。
    
    主要职责：
    1. 管理数据处理流程的各个环节
    2. 维护tokenizer和词汇表
    3. 提供统一的数据处理接口
    4. 处理不同模型类型的数据需求
    
    内部组件：
    - tokenizer: BERT模型的token化工具
    - label_encoder: 标签编码器（字符串标签 -> 数字）
    - vocab: 词汇表（词频统计）
    - word2idx: 词到索引的映射（传统模型用）
    - idx2word: 索引到词的映射（传统模型用）
    """
    
    def __init__(self, config=config):
        self.config = config                    # 全局配置
        self.tokenizer = None                   # BERT tokenizer
        self.label_encoder = LabelEncoder()     # 标签编码器
        self.vocab = {}                         # 词汇表（词:频次）
        self.word2idx = {}                      # 词->索引映射
        self.idx2word = {}                      # 索引->词映射
        
    def load_tokenizer(self, model_name: str = None):
        """加载tokenizer"""
        if model_name is None:
            model_name = self.config.PRETRAINED_MODEL_NAME
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info(f"成功加载tokenizer: {model_name}")
        except Exception as e:
            logger.error(f"加载tokenizer失败: {e}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        文本清洗函数
        ===========
        
        对原始文本进行清洗和规范化处理，提高模型训练质量。
        
        清洗步骤：
        1. 处理空值和None值
        2. 移除不需要的特殊字符，保留有意义的标点
        3. 规范化空格（多个空格合并为一个）
        4. 过滤过短的文本（噪声数据）
        
        保留字符：
        - 中文字符：\u4e00-\u9fa5
        - 英文字母和数字：\w
        - 基本标点：.,!?，。！？；：""''（）【】「」[]
        
        返回：清洗后的文本，如果文本无效则返回空字符串
        """
        if pd.isna(text) or text is None:
            return ""
        
        text = str(text).strip()
        
        # 移除特殊字符但保留中文、英文、数字和基本标点
        # 这一步去除emoji、特殊符号等噪声，保留有语义价值的字符
        text = re.sub(r'[^\u4e00-\u9fa5\w\s.,!?，。！？；：""''（）【】「」\[\]]', '', text)
        
        # 移除多余空格 - 将连续的空白字符替换为单个空格
        text = re.sub(r'\s+', ' ', text)
        
        # 移除过短文本 - 太短的文本通常缺乏情感信息
        if len(text.strip()) < self.config.MIN_LENGTH:
            return ""
        
        return text.strip()
    
    def segment_text(self, text: str) -> List[str]:
        """中文分词"""
        if not text:
            return []
        
        # 使用jieba分词
        words = jieba.lcut(text)
        
        # 过滤停用词和空词
        words = [word.strip() for word in words if word.strip() and len(word.strip()) > 1]
        
        return words
    
    def build_vocab(self, texts: List[str], min_freq: int = 2, max_vocab_size: int = 50000):
        """构建词汇表"""
        logger.info("开始构建词汇表...")
        
        word_freq = {}
        
        # 统计词频
        for text in texts:
            words = self.segment_text(text)
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # 按频率排序
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        # 构建词汇表
        self.vocab = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.word2idx = self.vocab.copy()
        
        idx = len(self.vocab)
        for word, freq in sorted_words:
            if freq >= min_freq and idx < max_vocab_size:
                self.vocab[word] = freq
                self.word2idx[word] = idx
                idx += 1
        
        # 反向映射
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        
        logger.info(f"词汇表构建完成，共 {len(self.word2idx)} 个词")
        return self.word2idx
    
    def text_to_sequence(self, text: str, max_length: int = None) -> List[int]:
        """文本转序列"""
        if max_length is None:
            max_length = self.config.MAX_LENGTH
        
        words = self.segment_text(text)
        sequence = [self.word2idx.get(word, self.word2idx['<UNK>']) for word in words]
        
        # 截断或填充
        if len(sequence) > max_length:
            sequence = sequence[:max_length]
        else:
            sequence.extend([self.word2idx['<PAD>']] * (max_length - len(sequence)))
        
        return sequence
    
    def load_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """加载数据"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        logger.info(f"加载数据文件: {file_path}")
        
        try:
            if file_path.suffix == '.csv':
                df = pd.read_csv(file_path)
            elif file_path.suffix == '.json':
                df = pd.read_json(file_path)
            elif file_path.suffix == '.txt':
                # 假设txt文件格式为: label\ttext
                df = pd.read_csv(file_path, sep='\t', names=[self.config.LABEL_COLUMN, self.config.TEXT_COLUMN])
            else:
                raise ValueError(f"不支持的文件格式: {file_path.suffix}")
            
            logger.info(f"成功加载数据，共 {len(df)} 条记录")
            return df
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            raise
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[List[str], List[int]]:
        """预处理数据"""
        logger.info("开始数据预处理...")
        
        # 检查必要列
        if self.config.TEXT_COLUMN not in df.columns:
            raise ValueError(f"数据中缺少文本列: {self.config.TEXT_COLUMN}")
        if self.config.LABEL_COLUMN not in df.columns:
            raise ValueError(f"数据中缺少标签列: {self.config.LABEL_COLUMN}")
        
        # 清洗文本
        df['cleaned_text'] = df[self.config.TEXT_COLUMN].apply(self.clean_text)
        
        # 过滤空文本
        df = df[df['cleaned_text'].str.len() > 0].copy()
        
        # 处理标签
        labels = df[self.config.LABEL_COLUMN].tolist()
        
        # 验证和处理标签
        labels = self._validate_and_process_labels(labels)
        
        texts = df['cleaned_text'].tolist()
        
        logger.info(f"预处理完成，有效数据 {len(texts)} 条")
        logger.info(f"标签分布: {pd.Series(labels).value_counts().to_dict()}")
        
        # 显示详细的情绪分布
        self._log_emotion_distribution(labels)
        
        return texts, labels
    
    def _validate_and_process_labels(self, labels: List) -> List[int]:
        """
        验证和处理标签数据
        ================
        
        支持两种标签格式：
        1. 数字标签：0-5 对应六种情绪
        2. 中文标签：愉悦、平淡、痛苦、愤慨、害怕、决绝
        
        验证标签范围是否在0-5之间，确保数据质量
        """
        processed_labels = []
        
        for label in labels:
            if isinstance(label, str):
                # 字符串标签转换为数字
                if label in self.config.LABEL_TO_ID:
                    processed_labels.append(self.config.LABEL_TO_ID[label])
                else:
                    logger.warning(f"未知的标签: {label}，跳过该样本")
                    continue
            elif isinstance(label, (int, float)):
                # 数字标签验证范围
                label = int(label)
                if 0 <= label <= 5:
                    processed_labels.append(label)
                else:
                    logger.warning(f"标签超出范围 [0-5]: {label}，跳过该样本")
                    continue
            else:
                logger.warning(f"无效的标签类型: {type(label)}，跳过该样本")
                continue
        
        logger.info(f"标签验证完成，有效标签 {len(processed_labels)} 个")
        return processed_labels
    
    def _log_emotion_distribution(self, labels: List[int]):
        """记录详细的情绪分布信息"""
        from collections import Counter
        
        label_counts = Counter(labels)
        total = len(labels)
        
        logger.info("=" * 50)
        logger.info("六维情绪分布详情:")
        logger.info("=" * 50)
        
        for label_id in range(6):
            count = label_counts.get(label_id, 0)
            percentage = (count / total * 100) if total > 0 else 0
            emotion_name = self.config.EMOTION_LABELS.get(label_id, f"未知({label_id})")
            logger.info(f"{label_id}. {emotion_name}: {count:4d} 条 ({percentage:5.1f}%)")
        
        logger.info("=" * 50)
    
    def create_datasets(self, texts: List[str], labels: List[int], test_size: float = 0.2, val_size: float = 0.1):
        """创建训练、验证、测试数据集"""
        logger.info("创建数据集...")
        
        # 首先分离测试集
        train_val_texts, test_texts, train_val_labels, test_labels = train_test_split(
            texts, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        # 再分离验证集
        if val_size > 0:
            val_size_adjusted = val_size / (1 - test_size)  # 调整验证集比例
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                train_val_texts, train_val_labels, test_size=val_size_adjusted, 
                random_state=42, stratify=train_val_labels
            )
        else:
            train_texts, val_texts = train_val_texts, []
            train_labels, val_labels = train_val_labels, []
        
        logger.info(f"数据集分割完成:")
        logger.info(f"  训练集: {len(train_texts)} 条")
        logger.info(f"  验证集: {len(val_texts)} 条")
        logger.info(f"  测试集: {len(test_texts)} 条")
        
        return {
            'train': (train_texts, train_labels),
            'val': (val_texts, val_labels) if val_texts else None,
            'test': (test_texts, test_labels)
        }
    
    def create_dataloaders(self, datasets: Dict, batch_size: int = None, num_workers: int = None):
        """创建DataLoader"""
        if batch_size is None:
            batch_size = self.config.BATCH_SIZE
        if num_workers is None:
            num_workers = self.config.NUM_WORKERS
        
        dataloaders = {}
        
        for split, data in datasets.items():
            if data is None:
                continue
                
            texts, labels = data
            dataset = TextDataset(
                texts=texts,
                labels=labels,
                tokenizer=self.tokenizer,
                max_length=self.config.MAX_LENGTH
            )
            
            shuffle = (split == 'train')
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=self.config.PIN_MEMORY
            )
            
            dataloaders[split] = dataloader
        
        logger.info("DataLoader创建完成")
        return dataloaders
    
    def save_processed_data(self, dataloaders: Dict, save_dir: Union[str, Path] = None):
        """保存处理后的数据"""
        if save_dir is None:
            save_dir = self.config.PROCESSED_DATA_DIR
        
        save_dir = Path(save_dir)
        ensure_dir(save_dir)
        
        # 保存DataLoader
        for split, dataloader in dataloaders.items():
            save_path = save_dir / f"{split}_loader.pkl"
            with open(save_path, 'wb') as f:
                pickle.dump(dataloader, f)
            logger.info(f"保存 {split} DataLoader 到 {save_path}")
        
        # 保存词汇表（如果存在）
        if self.word2idx:
            vocab_path = save_dir / "vocab.pkl"
            with open(vocab_path, 'wb') as f:
                pickle.dump({
                    'word2idx': self.word2idx,
                    'idx2word': self.idx2word,
                    'vocab': self.vocab
                }, f)
            logger.info(f"保存词汇表到 {vocab_path}")
        
        # 保存标签编码器
        if hasattr(self.label_encoder, 'classes_'):
            encoder_path = save_dir / "label_encoder.pkl"
            with open(encoder_path, 'wb') as f:
                pickle.dump(self.label_encoder, f)
            logger.info(f"保存标签编码器到 {encoder_path}")
    
    def load_processed_data(self, load_dir: Union[str, Path] = None) -> Dict:
        """加载处理后的数据"""
        if load_dir is None:
            load_dir = self.config.PROCESSED_DATA_DIR
        
        load_dir = Path(load_dir)
        dataloaders = {}
        
        # 加载DataLoader
        for split in ['train', 'val', 'test']:
            loader_path = load_dir / f"{split}_loader.pkl"
            if loader_path.exists():
                with open(loader_path, 'rb') as f:
                    dataloaders[split] = pickle.load(f)
                logger.info(f"加载 {split} DataLoader 从 {loader_path}")
        
        # 加载词汇表
        vocab_path = load_dir / "vocab.pkl"
        if vocab_path.exists():
            with open(vocab_path, 'rb') as f:
                vocab_data = pickle.load(f)
                self.word2idx = vocab_data['word2idx']
                self.idx2word = vocab_data['idx2word']
                self.vocab = vocab_data['vocab']
            logger.info(f"加载词汇表从 {vocab_path}")
        
        # 加载标签编码器
        encoder_path = load_dir / "label_encoder.pkl"
        if encoder_path.exists():
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            logger.info(f"加载标签编码器从 {encoder_path}")
        
        return dataloaders
    
    def process_pipeline(self, data_file: Union[str, Path] = None, save_processed: bool = True):
        """
        完整的数据处理流水线
        ==================
        
        这是数据处理的主要入口函数，按顺序执行所有数据处理步骤。
        
        处理流程：
        1. 数据加载 - 从文件加载原始数据
        2. 数据预处理 - 文本清洗和标签处理
        3. 模型适配 - 根据模型类型选择编码方式
           - BERT: 加载预训练tokenizer
           - 传统模型: 构建自定义词汇表
        4. 数据集划分 - 分为训练/验证/测试集
        5. DataLoader创建 - 生成批量数据加载器
        6. 数据持久化 - 保存处理结果供后续使用
        
        参数：
        - data_file: 数据文件路径，None时使用默认路径
        - save_processed: 是否保存处理后的数据
        
        返回：包含train/val/test的DataLoader字典
        """
        logger.info("开始数据处理流水线...")
        
        # 1. 加载数据 - 从原始文件读取数据
        if data_file is None:
            data_file = self.config.RAW_DATA_DIR / self.config.DATASET_NAME / self.config.TRAIN_FILE
        
        df = self.load_data(data_file)
        
        # 2. 预处理数据 - 清洗文本和处理标签
        texts, labels = self.preprocess_data(df)
        
        # 3. 加载tokenizer（如果使用BERT）或构建词汇表
        if self.config.MODEL_TYPE.lower() == 'bert':
            # BERT模型：使用预训练的tokenizer
            self.load_tokenizer()
        else:
            # 传统模型：从训练数据构建词汇表
            self.build_vocab(texts)
        
        # 4. 创建数据集 - 划分训练/验证/测试集
        datasets = self.create_datasets(texts, labels)
        
        # 5. 创建DataLoader - 生成批量数据加载器
        dataloaders = self.create_dataloaders(datasets)
        
        # 6. 保存处理后的数据 - 缓存结果加速后续加载
        if save_processed:
            self.save_processed_data(dataloaders)
        
        logger.info("数据处理流水线完成")
        return dataloaders


def main():
    """测试数据处理流程"""
    processor = DataProcessor()
    
    try:
        # 运行数据处理流水线
        dataloaders = processor.process_pipeline()
        
        # 查看数据样本
        train_loader = dataloaders['train']
        for batch in train_loader:
            print("Batch keys:", batch.keys())
            if 'input_ids' in batch:
                print("Input IDs shape:", batch['input_ids'].shape)
                print("Attention mask shape:", batch['attention_mask'].shape)
            print("Labels shape:", batch['label'].shape)
            break
        
        logger.info("数据处理测试完成")
        
    except Exception as e:
        logger.error(f"数据处理测试失败: {e}")
        raise


if __name__ == "__main__":
    main()