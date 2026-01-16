"""
CoMP: Convergence-aware operator-wise Mixed-Precision Training

主训练脚本，实现论文中的三阶段训练:
1. Stage1: Epoch-based 收敛感知采样 (确定 Stage1 OP List 精度)
2. Stage2: Batch-based 性能采样 (优化非 Stage1 算子精度)
3. Post-training: 使用最优精度计划进行完整训练

用法:
    torchrun --standalone --nproc_per_node 4 comp_train.py \
        --model_config configs/llama_350m.json \
        --lr 0.01 \
        --batch_size 128 \
        --total_batch_size 512 \
        --num_training_steps 60000 \
        --warmup_steps 6000 \
        --save_dir checkpoints/comp_350m
"""

import os
import sys
import argparse
import json
import time
import math
from datetime import datetime
from typing import Optional
from functools import partial

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from loguru import logger

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from transformers import AutoTokenizer, LlamaConfig
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from datasets import load_dataset

# CoMP 模块
from comp import (
    Stage1Config,
    LLAMA_STAGE1_CONFIG,
    create_llama_stage1_config,
    TCCompatibility,
    Stage1Sampler,
    PrecisionPlan,
    OpPrecision,
    create_plan_from_model,
    get_stage1_op_config,
)
from comp.modeling_llama_comp import CoMPLlamaForCausalLM


def parse_args():
    parser = argparse.ArgumentParser(description="CoMP Training")
    
    # 模型配置
    parser.add_argument("--model_config", type=str, required=True,
                        help="Path to model config JSON")
    
    # 数据配置  
    parser.add_argument("--dataset_name", type=str, default="allenai/c4",
                        help="Dataset name")
    parser.add_argument("--dataset_config", type=str, default="en",
                        help="Dataset config")
    parser.add_argument("--local_data", type=str, default=None,
                        help="Path to local JSONL data file (skip remote loading)")
    parser.add_argument("--tokenized_data", type=str, default=None,
                        help="Path to pre-tokenized dataset (skip tokenization)")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="Maximum sequence length")
    
    # 训练配置
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.0,
                        help="Weight decay")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Per-device batch size")
    parser.add_argument("--total_batch_size", type=int, default=512,
                        help="Total batch size (with gradient accumulation)")
    parser.add_argument("--num_training_steps", type=int, default=60000,
                        help="Total training steps")
    parser.add_argument("--warmup_steps", type=int, default=6000,
                        help="Warmup steps")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float32", "float16", "bfloat16"],
                        help="Training dtype")
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "linear"],
                        help="LR scheduler type")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1,
                        help="Minimum LR ratio for cosine scheduler")
    
    # CoMP 配置
    parser.add_argument("--steps_per_epoch", type=int, default=5000,
                        help="Steps per pseudo-epoch for Stage1")
    parser.add_argument("--loss_threshold", type=float, default=1.01,
                        help="Loss threshold for convergence (1.01 = 1%)")
    parser.add_argument("--skip_stage1", action="store_true",
                        help="Skip Stage1 and use default plan")
    parser.add_argument("--skip_stage2", action="store_true",
                        help="Skip Stage2")
    parser.add_argument("--load_plan", type=str, default=None,
                        help="Load precision plan from file")
    
    # 输出配置
    parser.add_argument("--save_dir", type=str, default="checkpoints/comp",
                        help="Checkpoint save directory")
    parser.add_argument("--eval_every", type=int, default=1000,
                        help="Evaluation frequency")
    parser.add_argument("--save_every", type=int, default=5000,
                        help="Checkpoint save frequency")
    parser.add_argument("--log_every", type=int, default=100,
                        help="Logging frequency")
    
    # Wandb 配置
    parser.add_argument("--wandb", action="store_true",
                        help="Enable wandb logging")
    parser.add_argument("--wandb_project", type=str, default="mixed-precision-training",
                        help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Wandb run name (default: auto with timestamp)")
    parser.add_argument("--wandb_entity", type=str, default=None,
                        help="Wandb entity/team name")
    
    return parser.parse_args()


def setup_distributed():
    """初始化分布式训练"""
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        global_rank = int(os.environ["RANK"])
        
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        
        return local_rank, world_size, global_rank
    else:
        return 0, 1, 0


def load_data(args, tokenizer, global_rank, world_size, silent=False):
    """加载和预处理数据，支持分布式训练
    
    支持三种数据源（优先级从高到低）：
    1. tokenized_data: 预处理好的数据（最快）
    2. local_data: 本地 JSONL 文件（需要 tokenization）
    3. 远程数据集（streaming 模式）
    """
    from torch.utils.data.distributed import DistributedSampler
    from datasets import load_from_disk
    
    # 检查数据源
    tokenized_data_path = getattr(args, 'tokenized_data', None)
    local_data_path = getattr(args, 'local_data', None)
    
    use_tokenized = tokenized_data_path and os.path.exists(tokenized_data_path)
    use_local = local_data_path and os.path.exists(local_data_path)
    
    # collate 函数
    def collate_fn(batch):
        input_ids = torch.stack([
            item["input_ids"].clone().detach() if isinstance(item["input_ids"], torch.Tensor) 
            else torch.as_tensor(item["input_ids"]) 
            for item in batch
        ])
        attention_mask = torch.stack([
            item["attention_mask"].clone().detach() if isinstance(item["attention_mask"], torch.Tensor)
            else torch.as_tensor(item["attention_mask"])
            for item in batch
        ])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
    
    # 方案1: 加载预处理好的数据（最快）
    if use_tokenized:
        if not silent and global_rank == 0:
            logger.info(f"Loading PRE-TOKENIZED dataset: {tokenized_data_path}")
        
        tokenized_dataset = load_from_disk(tokenized_data_path)
        
        if not silent and global_rank == 0:
            logger.info(f"  Loaded {len(tokenized_dataset):,} samples (skip tokenization)")
    
    # 方案2/3: 需要进行 tokenization
    else:
        if use_local:
            if not silent and global_rank == 0:
                logger.info(f"Loading LOCAL dataset: {local_data_path}")
            
            # 加载本地 JSONL 文件
            dataset = load_dataset(
                "json",
                data_files=local_data_path,
                split="train",
            )
        else:
            if not silent and global_rank == 0:
                logger.info(f"Loading dataset: {args.dataset_name}/{args.dataset_config} (streaming)")
            
            # 流式加载远程数据集
            dataset = load_dataset(
                args.dataset_name, 
                args.dataset_config, 
                split="train",
                streaming=True,
            )
        
        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=args.max_length,
                padding="max_length",
                return_tensors="pt",
            )
        
        # 执行 tokenization
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
        )
    
    # 【关键】分布式采样器，确保每个 GPU 看到不同的数据
    sampler = None
    if (use_tokenized or use_local) and world_size > 1:
        sampler = DistributedSampler(
            tokenized_dataset,
            num_replicas=world_size,
            rank=global_rank,
            shuffle=True,
        )
        if not silent and global_rank == 0:
            logger.info(f"Using DistributedSampler: {world_size} replicas, shuffle=True")
    
    # 创建 DataLoader
    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None and (use_tokenized or use_local)),
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
        drop_last=True,  # 丢弃最后不完整的 batch，避免多卡不同步
    )
    
    return dataloader


def create_optimizer(model, args):
    """创建优化器"""
    # 使用 AdamW
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    return optimizer


def create_scheduler(optimizer, num_training_steps, warmup_steps, scheduler_type="cosine", min_lr_ratio=0.1):
    """创建学习率调度器
    
    Args:
        scheduler_type: "cosine" 或 "linear"
        min_lr_ratio: cosine scheduler 的最小 LR 比例 (相对于初始 LR)
    """
    if scheduler_type == "cosine":
        # Cosine with warmup, decay to min_lr_ratio * initial_lr
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps,
            num_cycles=0.5,  # 半个周期 = 从 1 降到 min
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps,
        )
    return scheduler


def train_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    device,
    tokenizer,
    args,
    start_step,
    global_rank,
    world_size,
    scaler=None,  # GradScaler for mixed precision
):
    """训练一个 epoch，支持混合精度 (Loss Scaling)"""
    model.train()
    pad_idx = tokenizer.pad_token_id
    
    gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
    
    data_iter = iter(dataloader)
    total_loss = 0.0
    num_batches = 0
    
    for step in range(start_step, args.num_training_steps):
        batch_start_time = time.time()
        
        # 梯度累积
        for micro_step in range(gradient_accumulation):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()
            labels[labels == pad_idx] = -100
            
            outputs = model(**batch, labels=labels)
            loss = outputs.loss / gradient_accumulation
            
            # 使用 GradScaler 进行 loss scaling (如果启用)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            total_loss += outputs.loss.detach().item()
            num_batches += 1
        
        # 梯度更新 (使用 GradScaler)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        batch_time = time.time() - batch_start_time
        
        # 日志 - 每 100 步记录 loss 和 perplexity
        if step % args.log_every == 0 and global_rank == 0:
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
            lr = scheduler.get_last_lr()[0]
            scale = scaler.get_scale() if scaler is not None else 1.0
            logger.info(
                f"Step {step}/{args.num_training_steps} | "
                f"Loss: {avg_loss:.4f} | "
                f"PPL: {perplexity:.2f} | "
                f"LR: {lr:.6f} | "
                f"Scale: {scale:.0f} | "
                f"Time: {batch_time:.2f}s"
            )
            
            # Wandb logging
            if args.wandb and WANDB_AVAILABLE:
                log_dict = {
                    "train/loss": avg_loss,
                    "train/perplexity": perplexity,
                    "train/lr": lr,
                    "train/step_time": batch_time,
                    "train/step": step,
                }
                if scaler is not None:
                    log_dict["train/grad_scale"] = scale
                wandb.log(log_dict, step=step)
            
            total_loss = 0.0
            num_batches = 0
        
        # 保存检查点
        if step % args.save_every == 0 and step > 0 and global_rank == 0:
            save_path = os.path.join(args.save_dir, f"checkpoint_{step}")
            os.makedirs(save_path, exist_ok=True)
            
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }, os.path.join(save_path, "checkpoint.pt"))
            
            logger.info(f"Checkpoint saved to {save_path}")
    
    return step


def main():
    args = parse_args()
    
    # 设置分布式
    local_rank, world_size, global_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    
    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 配置日志 (带时间戳)
    if global_rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
        log_file = os.path.join(args.save_dir, f"train_{timestamp}.log")
        logger.add(
            log_file,
            rotation="100 MB",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        )
        logger.info(f"Log file: {log_file}")
        logger.info(f"Args: {args}")
        logger.info(f"World size: {world_size}")
        
        # 初始化 wandb
        if args.wandb:
            if not WANDB_AVAILABLE:
                logger.warning("wandb not installed, skipping wandb logging")
            else:
                # 从 model_config 提取模型名称
                model_name = os.path.basename(args.model_config).replace(".json", "")
                run_name = args.wandb_run_name or f"comp_{model_name}_{timestamp}"
                wandb.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    name=run_name,
                    config=vars(args),
                    dir=args.save_dir,
                    tags=["comp", "fp16-fp32", model_name],
                )
                logger.info(f"Wandb initialized: project={args.wandb_project}, run={run_name}")
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained("t5-base")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型配置
    with open(args.model_config, "r") as f:
        model_config_dict = json.load(f)
    
    model_config = LlamaConfig(**model_config_dict)
    
    if global_rank == 0:
        logger.info(f"Model config: {model_config}")
    
    # 创建 CoMP 模型
    model = CoMPLlamaForCausalLM(model_config)
    model = model.to(device)
    
    if global_rank == 0:
        num_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Model parameters: {num_params / 1e6:.2f}M")
    
    # 加载数据
    dataloader = load_data(args, tokenizer, global_rank, world_size)
    
    # 梯度累积
    gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
    
    if global_rank == 0:
        logger.info(f"Gradient accumulation: {gradient_accumulation}")
    
    # =========================================
    # Stage 1: Epoch-based 收敛感知采样
    # =========================================
    
    precision_plan = None
    
    if args.load_plan:
        # 加载已有计划
        if global_rank == 0:
            logger.info(f"Loading precision plan from {args.load_plan}")
        precision_plan = PrecisionPlan.load(args.load_plan)
    
    elif not args.skip_stage1:
        if global_rank == 0:
            logger.info("\n" + "=" * 60)
            logger.info("Starting Stage 1: Epoch-based Convergence-aware Sampling")
            logger.info("=" * 60)
        
        # 配置 Stage1 (含 TC 检查)
        stage1_config = create_llama_stage1_config(
            model_config=model_config,
            loss_threshold=args.loss_threshold,
            steps_per_epoch=args.steps_per_epoch,
        )
        
        if global_rank == 0 and stage1_config.tc_compat:
            logger.info(f"TC Compatibility Check:")
            logger.info(stage1_config.tc_compat.summary())
        
        # 创建优化器工厂函数
        def optimizer_fn():
            return create_optimizer(model, args)
        
        def scheduler_fn(optimizer, num_steps):
            # Stage1 采样用简单的 linear warmup (快速对比)
            warmup = max(num_steps // 10, 1)
            return create_scheduler(optimizer, num_steps, warmup, scheduler_type="linear")
        
        # 运行 Stage1
        stage1_sampler = Stage1Sampler(
            model=model,
            config=stage1_config,
            dataloader=dataloader,
            tokenizer=tokenizer,
            optimizer_fn=optimizer_fn,
            scheduler_fn=scheduler_fn,
            device=device,
            global_rank=global_rank,
            world_size=world_size,
            gradient_accumulation=gradient_accumulation,
            save_dir=args.save_dir,
            model_config=model_config,  # 用于 TC 检查
        )
        
        stage1_result = stage1_sampler.run()
        precision_plan = stage1_result.best_plan
        
        if global_rank == 0:
            logger.info(f"\nStage1 Best Plan: {stage1_result.best_plan_name}")
            logger.info(stage1_result.summary())
    
    else:
        if global_rank == 0:
            logger.info("Skipping Stage 1, using default FP32 plan")
        
        # 使用默认 FP32 (不需要重复导入，顶部已导入)
        stage1_op_config = get_stage1_op_config(LLAMA_STAGE1_CONFIG)
        precision_plan = create_plan_from_model(model, stage1_op_config)
    
    # =========================================
    # Stage 2: 简化设计 - 非 Stage1 算子全部 FP32
    # =========================================
    
    if precision_plan is not None:
        # 简化: 跳过 Stage2 采样，非 Stage1 算子直接设为 FP32
        non_stage1_ops = precision_plan.get_non_stage1_operators()
        for op in non_stage1_ops:
            precision_plan.operators[op.name].precision = OpPrecision.FP32
        
        if global_rank == 0:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 2: Simplified - Non-Stage1 ops set to FP32")
            logger.info("=" * 60)
            logger.info(f"  Non-Stage1 ops ({len(non_stage1_ops)}): all FP32")
            logger.info(f"  {precision_plan.summary()}")
    
    # =========================================
    # Post-training: 使用最优精度计划训练
    # =========================================
    
    if global_rank == 0:
        logger.info("\n" + "=" * 60)
        logger.info("Starting Post-training with Optimal Precision Plan")
        logger.info("=" * 60)
    
    # 重新初始化模型 (清除 Stage1/2 的状态，从头开始训练)
    model = CoMPLlamaForCausalLM(model_config)
    model = model.to(device)
    
    # 应用精度计划
    if precision_plan is not None:
        model.apply_precision_plan(precision_plan)
        if global_rank == 0:
            logger.info(f"Applied precision plan: {precision_plan.summary()}")
    else:
        if global_rank == 0:
            logger.info("No precision plan, using default FP32")
    
    # 分布式包装
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )
    
    # 【关键修复】重新创建 dataloader，确保从头开始读取数据
    if global_rank == 0:
        logger.info("Creating fresh dataloader for post-training...")
    dataloader = load_data(args, tokenizer, global_rank, world_size, silent=True)
    
    # 创建优化器和调度器
    optimizer = create_optimizer(model, args)
    scheduler = create_scheduler(
        optimizer, 
        args.num_training_steps, 
        args.warmup_steps,
        scheduler_type=args.scheduler,
        min_lr_ratio=args.min_lr_ratio
    )
    
    # 创建 GradScaler 用于混合精度训练的 Loss Scaling
    # 这是标准混合精度训练的关键：防止 FP16 梯度下溢
    scaler = torch.cuda.amp.GradScaler()
    if global_rank == 0:
        logger.info("GradScaler enabled for mixed precision training")
    
    # 训练
    train_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        tokenizer=tokenizer,
        args=args,
        start_step=0,
        global_rank=global_rank,
        world_size=world_size,
        scaler=scaler,
    )
    
    # 保存最终模型
    if global_rank == 0:
        final_path = os.path.join(args.save_dir, "final")
        os.makedirs(final_path, exist_ok=True)
        
        if hasattr(model, 'module'):
            model.module.save_pretrained(final_path)
        else:
            model.save_pretrained(final_path)
        
        # 保存精度计划
        if precision_plan is not None:
            precision_plan.save(os.path.join(final_path, "precision_plan.json"))
        
        logger.info(f"Final model saved to {final_path}")
        logger.info("Training complete!")
        
        # 关闭 wandb
        if args.wandb and WANDB_AVAILABLE:
            wandb.finish()
    
    # 清理
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
