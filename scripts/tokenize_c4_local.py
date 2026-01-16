#!/usr/bin/env python3
"""
预处理 C4 数据集：Tokenization

将 train.jsonl 转换为已 tokenized 的 Arrow 格式，训练时可直接加载。

用法:
    python scripts/tokenize_c4_local.py
    python scripts/tokenize_c4_local.py --num_proc 16  # 多进程加速
    python scripts/tokenize_c4_local.py --max_length 512  # 自定义长度
"""

import os
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer

# 设置 HuggingFace 镜像加速
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 默认配置
DEFAULT_INPUT = "/home/comp/Mixed-precision_Training/data/c4_local/train.jsonl"
DEFAULT_OUTPUT = "/home/comp/Mixed-precision_Training/data/c4_local/tokenized"
DEFAULT_MAX_LENGTH = 256
DEFAULT_NUM_PROC = 8


def main():
    parser = argparse.ArgumentParser(description="Tokenize C4 dataset")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT,
                        help="Input JSONL file path")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help="Output directory for tokenized dataset")
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH,
                        help="Maximum sequence length")
    parser.add_argument("--num_proc", type=int, default=DEFAULT_NUM_PROC,
                        help="Number of processes for tokenization")
    parser.add_argument("--tokenizer", type=str, default="t5-base",
                        help="Tokenizer to use")
    args = parser.parse_args()
    
    print("=" * 60)
    print("C4 数据集 Tokenization 预处理")
    print(f"输入: {args.input}")
    print(f"输出: {args.output}")
    print(f"最大长度: {args.max_length}")
    print(f"进程数: {args.num_proc}")
    print(f"Tokenizer: {args.tokenizer}")
    print("=" * 60)
    
    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"错误: 输入文件不存在: {args.input}")
        print("请先运行 download_c4_local.py 下载数据")
        return
    
    # 检查是否已经处理过
    if os.path.exists(args.output):
        print(f"\n警告: 输出目录已存在: {args.output}")
        response = input("是否覆盖? (y/N): ").strip().lower()
        if response != 'y':
            print("取消操作")
            return
        import shutil
        shutil.rmtree(args.output)
    
    # 加载 tokenizer
    print(f"\n[1/4] 加载 tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"  Vocab size: {tokenizer.vocab_size}")
    print(f"  Pad token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
    
    # 加载数据集
    print(f"\n[2/4] 加载数据集: {args.input}")
    dataset = load_dataset("json", data_files=args.input, split="train")
    print(f"  总记录数: {len(dataset):,}")
    
    # Tokenization 函数
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
            return_tensors=None,  # 返回 list，不是 tensor
        )
    
    # 执行 tokenization
    print(f"\n[3/4] Tokenization (num_proc={args.num_proc})...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=["text"],
        desc="Tokenizing",
    )
    print(f"  完成: {len(tokenized_dataset):,} 条")
    print(f"  字段: {tokenized_dataset.column_names}")
    
    # 保存
    print(f"\n[4/4] 保存到: {args.output}")
    tokenized_dataset.save_to_disk(args.output)
    
    # 统计大小
    total_size = 0
    for root, dirs, files in os.walk(args.output):
        for f in files:
            total_size += os.path.getsize(os.path.join(root, f))
    size_gb = total_size / 1024 / 1024 / 1024
    
    print(f"\n" + "=" * 60)
    print("Tokenization 完成!")
    print(f"  记录数: {len(tokenized_dataset):,}")
    print(f"  序列长度: {args.max_length}")
    print(f"  输出大小: {size_gb:.2f} GB")
    print(f"  输出路径: {args.output}")
    print("=" * 60)
    
    # 保存元信息
    import json
    meta = {
        "input": args.input,
        "tokenizer": args.tokenizer,
        "max_length": args.max_length,
        "num_samples": len(tokenized_dataset),
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
    }
    meta_path = os.path.join(args.output, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n元信息已保存到: {meta_path}")


if __name__ == "__main__":
    main()
