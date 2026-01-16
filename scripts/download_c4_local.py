#!/usr/bin/env python3
"""
下载 C4 数据集的一部分到本地，供训练使用
避免每次训练都从网络流式加载

支持增量下载：
- 每个分片单独保存
- 重启时自动检测已下载的分片
- 只下载缺失的分片

对于 60M 模型训练 (8 GPU DDP, 10000 steps, batch 64/GPU):
- 使用 DistributedSampler 分配数据
- Post-training: 10000 × 64 × 8 = 5.12M 条
- Stage1: 500 × 64 × 8 = 256K 条
- 总计: ~5.4M 条 (~5.4B tokens)
- 下载 16 个分片 (~5.6M 条, ~5.6B tokens) 确保足够
"""

import os
import json
from datasets import load_dataset
from tqdm import tqdm

# 禁用镜像站，使用 Clash 代理直连 HuggingFace
if "HF_ENDPOINT" in os.environ:
    del os.environ["HF_ENDPOINT"]

# 使用本地 Clash 代理（端口 7890）
os.environ["http_proxy"] = "http://127.0.0.1:7890"
os.environ["https_proxy"] = "http://127.0.0.1:7890"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

# 配置
NUM_SHARDS = 18  # 下载的分片数 (每个约 350K 条记录)
                 # 16 个分片 ≈ 5.6M 条，不够 8400 步 + Stage1
                 # 18 个分片 ≈ 6.3M 条，足够了
OUTPUT_DIR = "/home/comp/Mixed-precision_Training/data/c4_local"
SHARDS_DIR = os.path.join(OUTPUT_DIR, "shards")  # 分片目录
MAX_SAMPLES_PER_SHARD = None  # None = 取完整分片
MIN_VALID_COUNT = 300000  # 分片最小有效记录数，低于此值视为下载不完整


def get_shard_path(shard_idx: int) -> str:
    """获取分片文件路径"""
    return os.path.join(SHARDS_DIR, f"shard_{shard_idx:05d}.jsonl")


def check_existing_shards() -> dict:
    """检查已下载的分片"""
    existing = {}
    if not os.path.exists(SHARDS_DIR):
        return existing
    
    for shard_idx in range(NUM_SHARDS):
        shard_path = get_shard_path(shard_idx)
        if os.path.exists(shard_path):
            # 统计行数
            with open(shard_path, 'r', encoding='utf-8') as f:
                count = sum(1 for _ in f)
            existing[shard_idx] = count
    
    return existing


def download_shard(shard_idx: int) -> int:
    """下载单个分片，返回记录数"""
    shard_file = f"en/c4-train.{shard_idx:05d}-of-01024.json.gz"
    shard_path = get_shard_path(shard_idx)
    
    ds = load_dataset(
        "allenai/c4",
        data_files=shard_file,
        split="train",
        streaming=True,
    )
    
    count = 0
    with open(shard_path, 'w', encoding='utf-8') as f:
        for example in tqdm(ds, desc=f"Shard {shard_idx}"):
            f.write(json.dumps({"text": example["text"]}, ensure_ascii=False) + "\n")
            count += 1
            if MAX_SAMPLES_PER_SHARD and count >= MAX_SAMPLES_PER_SHARD:
                break
    
    return count


def merge_shards(existing_shards: dict) -> str:
    """合并所有分片为最终文件"""
    output_file = os.path.join(OUTPUT_DIR, "train.jsonl")
    
    total_count = 0
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for shard_idx in sorted(existing_shards.keys()):
            shard_path = get_shard_path(shard_idx)
            with open(shard_path, 'r', encoding='utf-8') as in_f:
                for line in in_f:
                    out_f.write(line)
                    total_count += 1
    
    return output_file, total_count


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SHARDS_DIR, exist_ok=True)
    
    print(f"=" * 60)
    print(f"C4 数据集下载器 (增量下载)")
    print(f"目标: {NUM_SHARDS} 个分片 (~{NUM_SHARDS * 350}K 条记录)")
    print(f"保存到: {OUTPUT_DIR}")
    print(f"=" * 60)
    
    # 检查已下载的分片
    existing_shards = check_existing_shards()
    
    if existing_shards:
        total_existing = sum(existing_shards.values())
        print(f"\n已下载 {len(existing_shards)}/{NUM_SHARDS} 个分片 ({total_existing:,} 条记录)")
        for idx, count in sorted(existing_shards.items()):
            status = "" if count >= MIN_VALID_COUNT else " [不完整，需重新下载]"
            print(f"  - 分片 {idx}: {count:,} 条{status}")
    else:
        print(f"\n未检测到已下载的分片，从头开始下载")
    
    # 找出需要下载的分片（不存在或记录数不足的）
    missing_shards = [i for i in range(NUM_SHARDS) 
                      if i not in existing_shards or existing_shards[i] < MIN_VALID_COUNT]
    
    if not missing_shards:
        print(f"\n所有 {NUM_SHARDS} 个分片已下载完成!")
    else:
        print(f"\n需要下载 {len(missing_shards)} 个分片: {missing_shards}")
        
        # 下载缺失的分片
        for shard_idx in missing_shards:
            print(f"\n[{shard_idx + 1}/{NUM_SHARDS}] 下载分片 {shard_idx}...")
            try:
                count = download_shard(shard_idx)
                existing_shards[shard_idx] = count
                print(f"  完成: {count:,} 条记录")
            except Exception as e:
                print(f"  失败: {e}")
                print(f"  请重新运行脚本继续下载")
                continue
    
    # 合并分片（只有当所有分片都完整时才合并）
    all_complete = (len(existing_shards) == NUM_SHARDS and 
                    all(count >= MIN_VALID_COUNT for count in existing_shards.values()))
    if all_complete:
        print(f"\n合并 {NUM_SHARDS} 个分片...")
        output_file, total_count = merge_shards(existing_shards)
        
        file_size = os.path.getsize(output_file) / 1024 / 1024 / 1024
        approx_tokens = total_count * 1000  # 每条约 1000 tokens
        
        print(f"\n" + "=" * 60)
        print(f"下载完成!")
        print(f"  总记录数: {total_count:,}")
        print(f"  估计 tokens: {approx_tokens / 1e9:.2f}B")
        print(f"  文件大小: {file_size:.2f} GB")
        print(f"  输出文件: {output_file}")
        print(f"=" * 60)
    else:
        complete_count = sum(1 for count in existing_shards.values() if count >= MIN_VALID_COUNT)
        print(f"\n部分下载完成: {complete_count}/{NUM_SHARDS} 个分片完整")
        print(f"请重新运行脚本继续下载剩余 {NUM_SHARDS - complete_count} 个分片")


if __name__ == "__main__":
    main()
