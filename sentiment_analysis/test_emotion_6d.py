#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
六维情绪分析快速测试脚本
=======================

这个脚本演示了六维情绪分类系统的功能，包括：
1. 数据处理和验证
2. 模拟预测结果展示
3. 情绪分布统计

使用方法：
python test_emotion_6d.py
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter

# 添加项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

try:
    from config import config
    from utils.logger import get_logger
    from data.data_processor import DataProcessor
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保在项目根目录下运行此脚本")
    sys.exit(1)

logger = get_logger(__name__)


class EmotionAnalysisDemo:
    """六维情绪分析演示类"""
    
    def __init__(self):
        self.emotion_labels = config.EMOTION_LABELS
        self.emotion_labels_en = config.EMOTION_LABELS_EN
        
    def test_data_loading(self):
        """测试数据加载和验证"""
        logger.info("🔍 测试数据加载和验证功能")
        logger.info("=" * 60)
        
        # 测试示例数据文件
        sample_file = project_root / "data" / "raw" / "emotion_dataset" / "expanded_train.csv"
        
        if not sample_file.exists():
            logger.warning(f"示例数据文件不存在: {sample_file}")
            return False
        
        try:
            # 加载数据
            df = pd.read_csv(sample_file)
            logger.info(f"✅ 成功加载数据文件，共 {len(df)} 条记录")
            
            # 验证数据格式
            required_columns = ['text', 'label']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                logger.error(f"❌ 缺少必要列: {missing_columns}")
                return False
            
            # 验证标签范围
            unique_labels = sorted(df['label'].unique())
            logger.info(f"📊 数据中的标签类别: {unique_labels}")
            
            invalid_labels = [label for label in unique_labels if label not in range(6)]
            if invalid_labels:
                logger.warning(f"⚠️  发现无效标签: {invalid_labels}")
            
            # 显示标签分布
            label_counts = df['label'].value_counts().sort_index()
            logger.info("\n📈 六维情绪数据分布:")
            logger.info("-" * 40)
            
            for label_id, count in label_counts.items():
                if label_id in self.emotion_labels:
                    percentage = (count / len(df)) * 100
                    emotion_name = self.emotion_labels[label_id]
                    logger.info(f"{label_id}. {emotion_name:6s}: {count:3d} 条 ({percentage:5.1f}%)")
            
            # 显示每个类别的示例
            logger.info("\n📝 各情绪类别示例:")
            logger.info("-" * 40)
            
            for label_id in range(6):
                if label_id in self.emotion_labels:
                    emotion_name = self.emotion_labels[label_id]
                    samples = df[df['label'] == label_id]['text'].head(2).tolist()
                    
                    logger.info(f"\n{label_id}. {emotion_name} ({self.emotion_labels_en[label_id]}):")
                    for i, sample in enumerate(samples, 1):
                        logger.info(f"   {i}) {sample}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 数据加载失败: {e}")
            return False
    
    def simulate_emotion_prediction(self):
        """模拟情绪预测功能"""
        logger.info("\n🤖 模拟六维情绪预测功能")
        logger.info("=" * 60)
        
        # 测试文本示例
        test_texts = [
            "这部电影太棒了，我从来没有看过这么精彩的作品！",
            "今天的工作很平常，按部就班地完成了",
            "失去了最重要的人，内心无比痛苦",
            "这种不公平的待遇让我愤怒不已",
            "面对未知的挑战，内心充满恐惧",
            "无论多么困难，我都要坚持到底"
        ]
        
        expected_emotions = [0, 1, 2, 3, 4, 5]  # 预期的情绪类别
        
        for i, text in enumerate(test_texts):
            # 模拟预测结果
            probabilities = np.random.dirichlet(np.ones(6))
            # 让预期情绪有更高的概率
            probabilities[expected_emotions[i]] += 0.5
            probabilities = probabilities / probabilities.sum()  # 重新归一化
            
            prediction = np.argmax(probabilities)
            confidence = probabilities[prediction]
            
            # 格式化输出
            logger.info(f"\n📝 测试文本 {i+1}: {text}")
            logger.info(f"🎯 预测情绪: {self.emotion_labels[prediction]} ({self.emotion_labels_en[prediction]})")
            logger.info(f"🎲 置信度: {'高' if confidence > 0.7 else '中' if confidence > 0.4 else '低'} ({confidence:.3f})")
            
            # 显示概率分布
            logger.info("📊 概率分布:")
            for j in range(6):
                emotion_name = self.emotion_labels[j]
                prob = probabilities[j]
                bar = "█" * int(prob * 15)
                logger.info(f"   {emotion_name:6s}: {prob:.3f} {bar}")
    
    def test_data_processor(self):
        """测试数据处理器"""
        logger.info("\n🔧 测试数据处理器功能")
        logger.info("=" * 60)
        
        try:
            processor = DataProcessor()
            
            # 测试标签验证功能
            test_labels = [0, 1, 2, 3, 4, 5, "愉悦", "平淡", "痛苦", "愤慨", "害怕", "决绝", 99, "未知情绪"]
            logger.info(f"🧪 测试标签: {test_labels}")
            
            validated_labels = processor._validate_and_process_labels(test_labels)
            logger.info(f"✅ 有效标签: {validated_labels}")
            
            # 测试情绪分布记录
            processor._log_emotion_distribution(validated_labels)
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 数据处理器测试失败: {e}")
            return False
    
    def show_system_info(self):
        """显示系统信息"""
        logger.info("🚀 六维情绪分析系统信息")
        logger.info("=" * 60)
        logger.info(f"📊 支持情绪类别数: {len(self.emotion_labels)}")
        logger.info(f"🎯 情绪类别: {list(self.emotion_labels.values())}")
        logger.info(f"🌍 多语言支持: 中文 + 英文")
        logger.info(f"🤖 支持模型: BERT, LSTM, TextCNN")
        logger.info(f"📁 项目路径: {project_root}")
        
        # 检查数据文件
        data_files = [
            "data/raw/emotion_dataset/sample_train.csv",
            "data/raw/emotion_dataset/expanded_train.csv"
        ]
        
        logger.info("\n📂 数据文件状态:")
        for file_path in data_files:
            full_path = project_root / file_path
            status = "✅ 存在" if full_path.exists() else "❌ 缺失"
            size = f"({full_path.stat().st_size} bytes)" if full_path.exists() else ""
            logger.info(f"   {file_path}: {status} {size}")
    
    def run_demo(self):
        """运行完整演示"""
        logger.info("🎭 六维情绪分析系统演示开始")
        logger.info("=" * 80)
        
        # 显示系统信息
        self.show_system_info()
        
        # 测试数据加载
        data_test_passed = self.test_data_loading()
        
        # 测试数据处理器
        processor_test_passed = self.test_data_processor()
        
        # 模拟预测功能
        self.simulate_emotion_prediction()
        
        # 总结
        logger.info("\n🎯 演示总结")
        logger.info("=" * 60)
        logger.info(f"📊 数据加载测试: {'✅ 通过' if data_test_passed else '❌ 失败'}")
        logger.info(f"🔧 数据处理测试: {'✅ 通过' if processor_test_passed else '❌ 失败'}")
        logger.info(f"🤖 预测功能演示: ✅ 完成")
        
        if data_test_passed and processor_test_passed:
            logger.info("\n🎉 系统就绪！可以开始训练六维情绪分类模型了！")
            logger.info("\n📖 快速开始命令:")
            logger.info("   python run.py process --data_path data/raw/emotion_dataset/expanded_train.csv")
            logger.info("   python run.py train --model_type bert --experiment_name emotion_6d")
        else:
            logger.info("\n⚠️  系统存在问题，请检查配置和数据文件")


def main():
    """主函数"""
    try:
        demo = EmotionAnalysisDemo()
        demo.run_demo()
    except KeyboardInterrupt:
        logger.info("\n👋 演示被用户中断")
    except Exception as e:
        logger.error(f"❌ 演示过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()