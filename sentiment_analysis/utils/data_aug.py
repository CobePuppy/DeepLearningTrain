"""
数据增强工具模块
提供各种文本数据增强方法
"""

import re
import random
from typing import List, Dict, Optional, Tuple
import jieba
import numpy as np
from config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class TextAugmenter:
    """文本数据增强器"""
    
    def __init__(self):
        # 同义词词典（简单示例，实际使用可以加载更完整的词典）
        self.synonym_dict = {
            "好": ["不错", "很好", "棒", "优秀", "赞"],
            "坏": ["差", "糟糕", "不好", "恶劣"],
            "喜欢": ["爱", "钟爱", "偏爱", "中意"],
            "讨厌": ["厌恶", "反感", "不喜欢", "嫌弃"],
            "漂亮": ["美丽", "好看", "美观", "靓丽"],
            "难看": ["丑陋", "不好看", "难看"],
            "快": ["迅速", "快速", "急速", "飞快"],
            "慢": ["缓慢", "迟缓", "慢吞吞"],
            "大": ["巨大", "庞大", "硕大", "宽大"],
            "小": ["微小", "细小", "迷你", "袖珍"],
            "多": ["众多", "许多", "大量", "很多"],
            "少": ["稀少", "不多", "缺少", "较少"],
            "高": ["很高", "高大", "高耸"],
            "低": ["很低", "矮小", "低矮"],
            "新": ["崭新", "全新", "最新"],
            "旧": ["陈旧", "老旧", "过时"]
        }
        
        # 停用词列表
        self.stop_words = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
            "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
            "自己", "这", "那", "里", "就是", "还", "对", "于", "起", "还是", "从", "只",
            "又", "下", "把", "或", "被", "什么", "这个", "那个", "这些", "那些", "因为",
            "所以", "但是", "然后", "如果", "虽然", "而且", "因此", "然而", "不过"
        }
    
    def synonym_replacement(self, text: str, n: int = 1) -> str:
        """
        同义词替换
        
        Args:
            text: 输入文本
            n: 替换词数
            
        Returns:
            增强后的文本
        """
        words = jieba.lcut(text)
        new_words = words.copy()
        
        # 找出可以替换的词
        replaceable_indices = []
        for i, word in enumerate(words):
            if word in self.synonym_dict:
                replaceable_indices.append(i)
        
        if not replaceable_indices:
            return text
        
        # 随机选择要替换的词
        replace_indices = random.sample(
            replaceable_indices, 
            min(n, len(replaceable_indices))
        )
        
        for idx in replace_indices:
            word = words[idx]
            synonyms = self.synonym_dict[word]
            new_word = random.choice(synonyms)
            new_words[idx] = new_word
        
        return ''.join(new_words) if len(new_words) > 0 else text
    
    def random_insertion(self, text: str, n: int = 1) -> str:
        """
        随机插入
        
        Args:
            text: 输入文本
            n: 插入词数
            
        Returns:
            增强后的文本
        """
        words = jieba.lcut(text)
        
        # 收集所有同义词
        all_synonyms = []
        for synonyms in self.synonym_dict.values():
            all_synonyms.extend(synonyms)
        
        if not all_synonyms:
            return text
        
        new_words = words.copy()
        
        for _ in range(n):
            # 随机选择一个同义词
            synonym = random.choice(all_synonyms)
            # 随机选择插入位置
            insert_idx = random.randint(0, len(new_words))
            new_words.insert(insert_idx, synonym)
        
        return ''.join(new_words)
    
    def random_swap(self, text: str, n: int = 1) -> str:
        """
        随机交换
        
        Args:
            text: 输入文本
            n: 交换次数
            
        Returns:
            增强后的文本
        """
        words = jieba.lcut(text)
        
        if len(words) < 2:
            return text
        
        new_words = words.copy()
        
        for _ in range(n):
            # 随机选择两个不同的位置
            idx1, idx2 = random.sample(range(len(new_words)), 2)
            # 交换
            new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
        
        return ''.join(new_words)
    
    def random_deletion(self, text: str, p: float = 0.1) -> str:
        """
        随机删除
        
        Args:
            text: 输入文本
            p: 删除概率
            
        Returns:
            增强后的文本
        """
        words = jieba.lcut(text)
        
        if len(words) == 1:
            return text
        
        new_words = []
        for word in words:
            # 非停用词且随机决定是否保留
            if word not in self.stop_words and random.random() > p:
                new_words.append(word)
            elif word in self.stop_words:
                new_words.append(word)  # 保留停用词
        
        # 确保至少保留一个词
        if not new_words:
            new_words = words[:1]
        
        return ''.join(new_words)
    
    def back_translation(self, text: str) -> str:
        """
        回译增强（简化版本，实际应该使用翻译API）
        这里提供一个框架，实际使用时需要集成翻译服务
        
        Args:
            text: 输入文本
            
        Returns:
            增强后的文本
        """
        # 这里应该调用翻译API进行中文->英文->中文的回译
        # 由于没有翻译API，这里只是简单返回原文本
        logger.warning("回译功能需要集成翻译API，当前返回原文本")
        return text
    
    def add_noise(self, text: str, noise_type: str = "char", noise_rate: float = 0.02) -> str:
        """
        添加噪声
        
        Args:
            text: 输入文本
            noise_type: 噪声类型 ("char": 字符级, "word": 词级)
            noise_rate: 噪声比例
            
        Returns:
            增强后的文本
        """
        if noise_type == "char":
            return self._add_char_noise(text, noise_rate)
        elif noise_type == "word":
            return self._add_word_noise(text, noise_rate)
        else:
            return text
    
    def _add_char_noise(self, text: str, noise_rate: float) -> str:
        """添加字符级噪声"""
        chars = list(text)
        n_chars_to_change = int(len(chars) * noise_rate)
        
        # 常用的相似字符
        similar_chars = {
            '0': ['O', 'o'],
            '1': ['l', 'I'],
            '2': ['Z', 'z'],
            '5': ['S', 's'],
            '8': ['B'],
            'O': ['0', 'o'],
            'o': ['0', 'O'],
            'l': ['1', 'I'],
            'I': ['1', 'l'],
            'S': ['5', 's'],
            's': ['5', 'S'],
            'B': ['8'],
            'Z': ['2', 'z'],
            'z': ['2', 'Z']
        }
        
        indices = random.sample(range(len(chars)), min(n_chars_to_change, len(chars)))
        
        for idx in indices:
            char = chars[idx]
            if char in similar_chars:
                chars[idx] = random.choice(similar_chars[char])
        
        return ''.join(chars)
    
    def _add_word_noise(self, text: str, noise_rate: float) -> str:
        """添加词级噪声"""
        words = jieba.lcut(text)
        n_words_to_change = int(len(words) * noise_rate)
        
        indices = random.sample(range(len(words)), min(n_words_to_change, len(words)))
        
        for idx in indices:
            word = words[idx]
            if word in self.synonym_dict:
                # 用同义词替换
                words[idx] = random.choice(self.synonym_dict[word])
            else:
                # 轻微改变（添加重复字符等）
                if len(word) > 1:
                    # 随机重复一个字符
                    repeat_idx = random.randint(0, len(word) - 1)
                    words[idx] = word[:repeat_idx] + word[repeat_idx] + word[repeat_idx:]
        
        return ''.join(words)
    
    def augment_sentence(
        self, 
        text: str, 
        methods: List[str] = None, 
        n_aug: int = 1,
        **kwargs
    ) -> List[str]:
        """
        对单个句子进行增强
        
        Args:
            text: 输入文本
            methods: 增强方法列表
            n_aug: 生成的增强样本数量
            **kwargs: 各方法的参数
            
        Returns:
            增强后的文本列表
        """
        if methods is None:
            methods = ["synonym_replacement", "random_insertion", "random_swap", "random_deletion"]
        
        augmented_texts = []
        
        for _ in range(n_aug):
            # 随机选择一种增强方法
            method = random.choice(methods)
            
            if method == "synonym_replacement":
                n = kwargs.get("sr_n", 1)
                aug_text = self.synonym_replacement(text, n)
            elif method == "random_insertion":
                n = kwargs.get("ri_n", 1)
                aug_text = self.random_insertion(text, n)
            elif method == "random_swap":
                n = kwargs.get("rs_n", 1)
                aug_text = self.random_swap(text, n)
            elif method == "random_deletion":
                p = kwargs.get("rd_p", 0.1)
                aug_text = self.random_deletion(text, p)
            elif method == "back_translation":
                aug_text = self.back_translation(text)
            elif method == "add_noise":
                noise_type = kwargs.get("noise_type", "char")
                noise_rate = kwargs.get("noise_rate", 0.02)
                aug_text = self.add_noise(text, noise_type, noise_rate)
            else:
                aug_text = text
            
            # 确保增强后的文本与原文本不同
            if aug_text != text and aug_text.strip():
                augmented_texts.append(aug_text)
        
        return augmented_texts
    
    def augment_dataset(
        self,
        texts: List[str],
        labels: List[int],
        aug_per_sample: int = 1,
        methods: List[str] = None,
        balance_classes: bool = True,
        **kwargs
    ) -> Tuple[List[str], List[int]]:
        """
        对整个数据集进行增强
        
        Args:
            texts: 文本列表
            labels: 标签列表
            aug_per_sample: 每个样本生成的增强样本数
            methods: 增强方法列表
            balance_classes: 是否平衡类别
            **kwargs: 增强方法参数
            
        Returns:
            增强后的文本和标签列表
        """
        logger.info(f"开始数据增强，原始样本数: {len(texts)}")
        
        augmented_texts = []
        augmented_labels = []
        
        # 如果需要平衡类别，计算各类别的样本数
        if balance_classes:
            from collections import Counter
            label_counts = Counter(labels)
            max_count = max(label_counts.values())
            
            logger.info(f"原始标签分布: {dict(label_counts)}")
            
            for text, label in zip(texts, labels):
                augmented_texts.append(text)
                augmented_labels.append(label)
                
                # 计算需要增强的数量以达到平衡
                current_count = label_counts[label]
                needed_augs = max_count - current_count
                
                if needed_augs > 0:
                    # 为少数类生成更多增强样本
                    actual_aug_per_sample = min(needed_augs, aug_per_sample * 2)
                else:
                    actual_aug_per_sample = aug_per_sample
                
                # 生成增强样本
                aug_texts = self.augment_sentence(
                    text, methods, actual_aug_per_sample, **kwargs
                )
                
                augmented_texts.extend(aug_texts)
                augmented_labels.extend([label] * len(aug_texts))
        else:
            # 普通增强，不考虑类别平衡
            for text, label in zip(texts, labels):
                augmented_texts.append(text)
                augmented_labels.append(label)
                
                aug_texts = self.augment_sentence(
                    text, methods, aug_per_sample, **kwargs
                )
                
                augmented_texts.extend(aug_texts)
                augmented_labels.extend([label] * len(aug_texts))
        
        logger.info(f"数据增强完成，增强后样本数: {len(augmented_texts)}")
        
        # 打乱数据
        combined = list(zip(augmented_texts, augmented_labels))
        random.shuffle(combined)
        augmented_texts, augmented_labels = zip(*combined)
        
        return list(augmented_texts), list(augmented_labels)


def test_augmenter():
    """测试数据增强功能"""
    augmenter = TextAugmenter()
    
    # 测试文本
    test_text = "这个产品质量很好，我非常喜欢"
    
    print(f"原始文本: {test_text}")
    print("=" * 50)
    
    # 测试各种增强方法
    print("同义词替换:", augmenter.synonym_replacement(test_text, 2))
    print("随机插入:", augmenter.random_insertion(test_text, 1))
    print("随机交换:", augmenter.random_swap(test_text, 1))
    print("随机删除:", augmenter.random_deletion(test_text, 0.1))
    print("字符噪声:", augmenter.add_noise(test_text, "char", 0.05))
    print("词级噪声:", augmenter.add_noise(test_text, "word", 0.1))
    
    print("\n批量增强:")
    aug_texts = augmenter.augment_sentence(test_text, n_aug=3)
    for i, aug_text in enumerate(aug_texts, 1):
        print(f"{i}. {aug_text}")
    
    print("\n数据集增强测试:")
    test_texts = [
        "这个产品质量很好",
        "服务态度很差",
        "价格便宜实惠",
        "物流速度很慢"
    ]
    test_labels = [1, 0, 1, 0]  # 1: 正面, 0: 负面
    
    aug_texts, aug_labels = augmenter.augment_dataset(
        test_texts, test_labels, aug_per_sample=2
    )
    
    print(f"原始样本数: {len(test_texts)}")
    print(f"增强后样本数: {len(aug_texts)}")
    
    for i, (text, label) in enumerate(zip(aug_texts[:10], aug_labels[:10])):
        print(f"{i+1}. [{label}] {text}")


if __name__ == "__main__":
    test_augmenter()