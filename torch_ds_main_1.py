import os
import time
import json
import random
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict

from typing import Optional, Dict, List

import torch
import torch.nn as nn
import torch.utils.data
import torch.distributed as dist

import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import LlamaForCausalLM as HF_LlamaForCausalLM

import datasets
import datasets.distributed

from tqdm import tqdm
from loguru import logger

from peft_pretraining import training_utils, args_utils
from peft_pretraining.dataloader import PreprocessedIterableDataset
from peft_pretraining.modeling_llama import LlamaForCausalLM, PrecisionType  # 导入精度枚举类型

import bitsandbytes as bnb
from galore_torch import GaLoreAdamW, GaLoreAdamW8bit, GaLoreAdafactor

# Wandb 支持 (可选)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

transformers.logging.set_verbosity_error()

def parse_args(args):
    parser = argparse.ArgumentParser()

    # 保持原有参数定义...
    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--use_hf_model", default=False, action="store_true")
    parser.add_argument("--continue_from", type=str, default=None)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--optimizer", default="Adam")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["linear", "cosine", "cosine_restarts"])
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument("--num_training_steps", type=int, default=10_000)
    parser.add_argument("--max_train_tokens", type=training_utils.max_train_tokens_to_number, default=None)
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--tags", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_bf16_supported() else "float32")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--grad_clipping", type=float, default=0.0)   
    parser.add_argument("--dynamic_quant", default=False)
    parser.add_argument("--quant_bits", type=int, default=8)
    parser.add_argument("--bits_high", type=int, default=8)
    parser.add_argument("--bits_low", type=int, default=4)
    parser.add_argument("--beta1", type=float, default=0.0)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--update_proj_gap", type=int, default=50)
    parser.add_argument("--galore_scale", type=float, default=1.0)
    parser.add_argument("--proj_type", type=str, default="std")
    parser.add_argument("--single_gpu", default=False, action="store_true")

    # 低精度层配置参数（使用模型支持的精度类型）
    parser.add_argument(
        "--low_precision_layers", 
        type=str, 
        default="", 
        help="按层指定低精度类型，格式为'层索引:精度类型,层索引:精度类型'，支持FP16/FP32/FP16"
    )
    
    # GSS/GNMR 相关参数 (基于论文最佳设置)
    # 对于 BF16/FP32 混合精度，推荐使用两阶段阈值: 初始 1.5, 主训练 1.1
    parser.add_argument("--gss_threshold", type=float, default=1.5, 
                        help="GSS/GNMR 阈值，超过此值切换到 FP32 (论文推荐 1.5)")
    parser.add_argument("--gss_threshold_main", type=float, default=1.1,
                        help="主训练阶段 GSS 阈值 (两阶段策略，论文推荐 1.1)")
    parser.add_argument("--gss_init_ratio", type=float, default=0.025,
                        help="初始阶段步数比例 (默认 2.5%%，之后切换到 gss_threshold_main)")
    parser.add_argument("--gss_increase_threshold", type=float, default=1e9, 
                        help="GSS 增长阈值 (BF16/FP32 混合精度不使用，设为 1e9 禁用)")
    parser.add_argument("--max_fp32_layers", type=int, default=2, 
                        help="FP32 层的最大数量上限 (论文推荐约 25%% 层数)")
    
    # Wandb 参数
    parser.add_argument("--wandb", action="store_true",
                        help="启用 wandb 日志记录")
    parser.add_argument("--wandb_project", type=str, default="mixed-precision-training",
                        help="Wandb 项目名称")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Wandb run 名称 (默认自动生成)")
    parser.add_argument("--wandb_entity", type=str, default=None,
                        help="Wandb entity (用户名或团队名)")
    
    args = parser.parse_args(args)
    args = args_utils.check_args_torchrun_main(args)
    return args


class GSSMonitor:
    def __init__(self, model, log_dir="gss_logs", target_layers=None):
        self.history = defaultdict(lambda: {'total': 0.0, 'count': 0, 'current': 0.0})
        self.full_history = defaultdict(list)
        self.recent_history = defaultdict(list)  # 最近5步的GSS值
        self.target_layers = target_layers or ["mlp", "attn"]
        self.hooks = []
        self.log_dir = log_dir
        self.step = 1

        # 注册钩子监控参数梯度
        monitored_modules = set()
        for name, param in model.named_parameters():
            if param.requires_grad and any(layer in name for layer in self.target_layers):
                layer_id = self._extract_layer_id(name)
                if layer_id is not None:
                    monitored_modules.add(layer_id)
                    hook = param.register_hook(
                        lambda grad, lid=layer_id: self._record_grad(grad, lid)
                    )
                    self.hooks.append(hook)
        
        os.makedirs(log_dir, exist_ok=True)
        self.csv_path = os.path.join(log_dir, "gss_log.csv")
        with open(self.csv_path, 'w') as f:
            f.write("step,layer_id,gss,gss_increase\n")
    
    def _extract_layer_id(self, param_name):
        parts = param_name.split('.')
        for i, part in enumerate(parts):
            if part == 'layers' and i + 1 < len(parts) and parts[i+1].isdigit():
                return parts[i+1]
        return None
    
    def _record_grad(self, grad, layer_id):
        grad_norm = torch.norm(grad, p=2).item()
        self.history[layer_id]['total'] += grad_norm
        self.history[layer_id]['count'] += 1
        self.history[layer_id]['current'] = grad_norm
    
    def calculate_gss(self):
        gss_values = {}
        gss_increase_values = {}
        
        for layer_id, stats in self.history.items():
            if self.step > 1 and stats['count'] > 1:
                avg = (stats['total'] - stats['current']) / (stats['count'] - 1)
                gss = stats['current'] / (avg + 1e-12)
            else:
                gss = 1.0  # 初始值
            
            gss_values[layer_id] = gss
            
            # 计算GSS_increase
            if len(self.recent_history[layer_id]) >= 5:
                recent_avg = sum(self.recent_history[layer_id][-5:]) / 5
                gss_increase = gss - recent_avg
            else:
                gss_increase = 0.0
                
            gss_increase_values[layer_id] = gss_increase
        
        return gss_values, gss_increase_values
    
    def log_step(self):
        gss_data, gss_increase_data = self.calculate_gss()
        
        for layer_id, gss in gss_data.items():
            self.full_history[layer_id].append(gss)
            self.recent_history[layer_id].append(gss)
            if len(self.recent_history[layer_id]) > 100:
                self.recent_history[layer_id].pop(0)
        
        with open(self.csv_path, 'a') as f:
            for layer_id, gss in gss_data.items():
                gss_increase = gss_increase_data[layer_id]
                f.write(f"{self.step},{layer_id},{gss:.6f},{gss_increase:.6f}\n")
        
        self.step += 1
        return gss_data, gss_increase_data
    
    def export_history(self, fmt="parquet", filename=None):
        data = []
        for layer_id, gss_list in self.full_history.items():
            for step, gss in enumerate(gss_list):
                if step >= 5:
                    recent_avg = sum(gss_list[max(0, step-5):step]) / min(5, step)
                    gss_increase = gss - recent_avg
                else:
                    gss_increase = 0.0
                data.append({
                    "layer_id": layer_id,
                    "step": step,
                    "gss": gss,
                    "gss_increase": gss_increase
                })
        
        df = pd.DataFrame(data)
        if not filename:
            filename = f"full_gss_history.{fmt}"
        output_path = os.path.join(self.log_dir, filename)
        
        if fmt == "csv":
            df.to_csv(output_path, index=False)
        elif fmt == "parquet":
            df.to_parquet(output_path)
        elif fmt == "json":
            with open(output_path, 'w') as f:
                json.dump(df.to_dict(orient="records"), f, indent=2)
        else:
            raise ValueError(f"不支持的格式: {fmt}")
        
        print(f"GSS完整历史已导出至: {output_path}")
        return output_path
    
    def release(self):
        for hook in self.hooks:
            hook.remove()


def setup_logging(logfile):
    log_dir = os.path.dirname(logfile)
    os.makedirs(log_dir, exist_ok=True)
    
    logger.add(
        logfile,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        rotation="10 MB",
        compression="zip",
        enqueue=True
    )


class PrecisionManager:
    """精度管理器：基于GSS和GSS_increase动态调整层精度，适配模型的精度控制接口"""
    def __init__(self, model, args):
        self.args = args
        # 获取原始模型（剥离DDP包装）
        self.model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        self.step = 0
        
        # 初始化GSS监控
        self.gss_monitor = GSSMonitor(
            model, 
            log_dir=os.path.join(args.save_dir, "gss_logs") if args.save_dir else "gss_logs"
        )
        
        # 状态记录 - 使用字符串存储精度类型，避免枚举传递错误
        self.current_precision = {}  # layer_id: "FP32" | "FP16" | "FP16"
        self.lock_counter = defaultdict(int)  # 切换锁计数器
        self.precision_history = defaultdict(list)  # 精度历史记录
        
        # 初始化所有可调整层为FP16
        for name, _ in self.model.named_parameters():
            layer_id = self.gss_monitor._extract_layer_id(name)
            if layer_id and layer_id not in self.current_precision:
                self.current_precision[layer_id] = "FP16"
        
        # 应用初始精度配置
        self._apply_precision_changes()
    
    def _get_current_threshold(self):
        """获取当前 GSS 阈值 (支持两阶段策略)"""
        # 计算初始阶段的步数
        total_steps = getattr(self.args, 'num_training_steps', 10000)
        init_steps = int(total_steps * self.args.gss_init_ratio)
        
        # 两阶段阈值策略
        if self.step < init_steps:
            return self.args.gss_threshold  # 初始阶段用较宽松的阈值
        else:
            # 主训练阶段使用 gss_threshold_main (如果设置了)
            return getattr(self.args, 'gss_threshold_main', self.args.gss_threshold)
    
    def update_precision_policy(self):
        """更新精度策略，加入GSS_increase判据和两阶段阈值"""
        self.step += 1
        
        # 前100步保持初始状态
        if self.step < 100:
            return
        
        # 获取最新GSS数据和GSS_increase数据
        gss_data, gss_increase_data = self.gss_monitor.log_step()
        
        # 获取当前阈值 (两阶段策略)
        current_threshold = self._get_current_threshold()
        
        # 统计当前FP32层数量
        current_fp32_count = sum(1 for prec in self.current_precision.values() 
                                if prec == "FP32")
        
        # 动态调整策略
        for layer_id, gss in gss_data.items():
            gss_increase = gss_increase_data.get(layer_id, 0.0)
            
            # 检查锁定状态
            if self.lock_counter[layer_id] > 0:
                self.lock_counter[layer_id] -= 1
                continue
            
            current_prec = self.current_precision.get(layer_id, "FP16")
            
            # 判断是否需要切换到FP32：满足任一条件
            switch_to_fp32 = False
            if current_prec != "FP32":
                # 检查GSS阈值条件 (使用两阶段阈值)
                if gss > current_threshold:
                    switch_to_fp32 = True
                # 检查GSS增长条件（至少有5步历史数据）
                elif len(self.gss_monitor.recent_history[layer_id]) >= 5 and \
                     gss_increase > self.args.gss_increase_threshold:
                    switch_to_fp32 = True
            
            if switch_to_fp32:
                # 检查是否已达FP32层上限
                if current_fp32_count < self.args.max_fp32_layers:
                    self.current_precision[layer_id] = "FP32"
                    self.lock_counter[layer_id] = 100  # 锁定100步，防止频繁切换
                    current_fp32_count += 1
                    logger.info(
                        f"层 {layer_id} 切换到FP32 (GSS: {gss:.2f} > {current_threshold:.2f}, "
                        f"GSS增长: {gss_increase:.2f})"
                    )
            
            # 判断是否需要切换回FP16 (使用当前阈值)
            elif current_prec == "FP32" and gss <= current_threshold:
                self.current_precision[layer_id] = "FP16"
                self.lock_counter[layer_id] = 100  # 锁定100步，防止频繁切换
                current_fp32_count -= 1
                logger.info(
                    f"层 {layer_id} 切换到FP16 (GSS: {gss:.2f} <= {current_threshold:.2f}, "
                    f"GSS增长: {gss_increase:.2f})"
                )
        
        # 应用精度变化到模型
        self._apply_precision_changes()
    
    def _apply_precision_changes(self):
        """通过模型提供的接口应用精度配置，使用字符串名称避免枚举错误"""
        # 构建精度配置字典 {层索引: 精度类型字符串}
        precision_dict = {}
        for layer_id_str, precision in self.current_precision.items():
            try:
                layer_idx = int(layer_id_str)
                # 只使用字符串传递，避免枚举实例
                precision_dict[layer_idx] = precision
            except ValueError:
                logger.warning(f"无效的层ID: {layer_id_str}，跳过精度设置")
        
        # 使用模型提供的接口更新精度配置
        if hasattr(self.model, 'set_low_precision_layers'):
            # 传递字符串类型的精度标识，由模型内部转换为枚举
            self.model.set_low_precision_layers(precision_dict)
        else:
            # 兼容处理：直接更新层的精度属性
            for layer_idx, layer in enumerate(self.model.model.layers):
                if layer_idx in precision_dict:
                    # 尝试直接设置字符串或转换为枚举
                    if hasattr(layer, 'low_precision'):
                        if isinstance(layer.low_precision, PrecisionType):
                            # 模型期望枚举类型，进行转换
                            layer.low_precision = PrecisionType[precision_dict[layer_idx]]
                        else:
                            # 模型期望字符串类型
                            layer.low_precision = precision_dict[layer_idx]
                    # 强制刷新层内精度相关的张量类型
                    if hasattr(layer, 'refresh_precision'):
                        layer.refresh_precision()
    
    def print_precision_status(self, interval=50):
        if self.step % interval != 0:
            return
        
        fp32_layers = [lid for lid, prec in self.current_precision.items() 
                      if prec == "FP32"]
        print(f"\nStep {self.step} 精度状态:")
        print(f"FP32层数量: {len(fp32_layers)}/{len(self.current_precision)} (上限: {self.args.max_fp32_layers})")
        print("当前FP32层:")
        for lid in fp32_layers[:5]:
            print(f" - 层 {lid}")
    
    def export_precision_history(self, fmt="csv"):
        data = []
        for layer_id, prec_list in self.precision_history.items():
            for step, prec in enumerate(prec_list):
                data.append({
                    "layer_id": layer_id,
                    "step": step,
                    "precision": prec,
                    "is_fp32": prec == "FP32"
                })
        
        df = pd.DataFrame(data)
        if self.args.save_dir:
            path = os.path.join(self.args.save_dir, f"precision_history.{fmt}")
            if fmt == "csv":
                df.to_csv(path, index=False)
            elif fmt == "parquet":
                df.to_parquet(path)
            return path
    
    def release(self):
        self.gss_monitor.release()


@torch.no_grad()
def evaluate_model(model, preprocess_batched, pad_idx, global_rank, world_size, device, batch_size, model_dtype=torch.float16):
    _time = time.time()
    val_data = datasets.load_dataset("allenai/c4", "en", split="validation", streaming=True)
    val_data = val_data.shuffle(seed=42)
    logger.info(f"Loaded validation dataset in {time.time() - _time:.2f} seconds")

    if not args.single_gpu:
        val_data = datasets.distributed.split_dataset_by_node(val_data, rank=global_rank, world_size=world_size)

    val_data_mapped = val_data.map(
        preprocess_batched,
        batched=True,
        remove_columns=["text", "timestamp", "url"],
    )
    val_data_mapped.batch = lambda batch_size: training_utils.batch_fn(val_data_mapped, batch_size)

    # 减少 eval tokens 加快评估速度 (1M tokens 约 4000 个 batch)
    target_eval_tokens = 1_000_000
    evaluated_on_tokens = 0
    total_loss = torch.tensor(0.0).to(device)
    total_batches = 0
    logger.info(f"Eval set prepared in {time.time() - _time:.2f} seconds")

    eval_start = time.time()
    for batch in val_data_mapped.batch(batch_size=batch_size):
        if evaluated_on_tokens > target_eval_tokens:
            break
        total_batches += 1

        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        # 模型内部逐层控制精度，不使用全局 autocast
        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach()

        evaluated_on_tokens += (batch["input_ids"] != pad_idx).sum().item() * world_size
        
        # 每 100 个 batch 打印进度
        if total_batches % 100 == 0 and global_rank == 0:
            logger.info(f"Eval progress: {evaluated_on_tokens/1e6:.2f}M / {target_eval_tokens/1e6:.1f}M tokens")

    total_loss = total_loss / max(total_batches, 1)  # 防止除零

    # Gather losses across all GPUs
    gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, total_loss)
    total_loss = sum([t.item() for t in gathered_losses]) / world_size

    return total_loss, evaluated_on_tokens


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    assert "LOCAL_RANK" in os.environ, "torchrun should set LOCAL_RANK"
    global_rank = int(os.environ['RANK'])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    logger.info(f"Global rank {global_rank}, local rank {local_rank}, device: {torch.cuda.current_device()}")

    dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)

    logger.info("Process group initialized")
    device = f"cuda:{local_rank}"

    if args.total_batch_size is not None:
        if args.gradient_accumulation is None:
            assert args.total_batch_size % world_size == 0, "total_batch_size must be divisible by world_size"
            args.gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
            assert args.gradient_accumulation > 0, "gradient_accumulation must be greater than 0"

    assert args.gradient_accumulation * args.batch_size * world_size == args.total_batch_size, \
        "gradient_accumulation * batch_size * world_size must be equal to total_batch_size"

    # 仅让rank 0输出日志
    if global_rank != 0:
        logger.remove()
            
    logger.info(f"Using dist with rank {global_rank} (only rank 0 will log)")
    logger.info("*" * 40)
    logger.info(f"Starting training with the arguments")
    for k, v in vars(args).items():
        logger.info(f"{k:30} {v}")
    logger.info("*" * 40)

    # 加载数据集 (使用 HuggingFace 镜像)
    data = datasets.load_dataset("allenai/c4", "en", split="train", streaming=True)
    seed_for_shuffle = 42 
    logger.info(f"Shuffling data with seed {seed_for_shuffle}")
    data = data.shuffle(seed=seed_for_shuffle)
    if not args.single_gpu:
        data = datasets.distributed.split_dataset_by_node(
            data, rank=global_rank, world_size=world_size,
        )

    # 初始化tokenizer (从 HuggingFace Hub 加载)
    tokenizer = AutoTokenizer.from_pretrained("t5-base", model_max_length=args.max_length)

    def preprocess_batched(batch):
        return tokenizer(
            batch["text"],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

    dataset = PreprocessedIterableDataset(data, tokenizer, batch_size=args.batch_size, max_length=args.max_length)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.workers)

    # 解析低精度层配置为字符串类型（关键修改：避免直接使用枚举）
    low_precision_dict = {}
    if args.low_precision_layers:
        for item in args.low_precision_layers.split(","):
            idx_str, dtype_str = item.split(":")
            layer_idx = int(idx_str)
            # 直接存储字符串，由模型内部转换为枚举
            low_precision_dict[layer_idx] = dtype_str
    
    # 初始化模型并配置低精度层
    model_config = AutoConfig.from_pretrained(args.model_config)
    if args.use_hf_model:
        model = AutoModelForCausalLM.from_config(model_config)
    else:
        model = LlamaForCausalLM(model_config)
    
    # 使用模型提供的接口设置初始低精度层（传递字符串）
    if hasattr(model, 'set_low_precision_layers'):
        model.set_low_precision_layers(low_precision_dict)
    else:
        logger.warning("模型不支持set_low_precision_layers方法，使用兼容模式设置精度")


    if args.activation_checkpointing:
        model.gradient_checkpointing_enable()

    # 加载检查点（如果有）
    global_step = 0
    update_step = 0
    beginning_step = 0
    tokens_seen = 0
    tokens_seen_before = 0

    if args.continue_from is not None:
        logger.info("*" * 40)
        logger.info(f"Loading model from {args.continue_from}")
        checkpoint_path = os.path.join(args.continue_from, "pytorch_model.bin")
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
        logger.info(f"Model successfully loaded (strict=True policy)")

        if os.path.exists(os.path.join(args.continue_from, "training_state.json")):
            logger.info(f"Loading training state from {args.continue_from}")
            with open(os.path.join(args.continue_from, "training_state.json")) as f:
                _old_state = json.load(f)
            global_step = _old_state["global_step"]
            update_step = _old_state["update_step"]
            tokens_seen = _old_state["tokens_seen"]
            tokens_seen_before = _old_state["tokens_seen_before"]
            logger.info(f"Will train for {args.num_training_steps - update_step} update steps")
        else:
            logger.warning(f"Did not find training state in {args.continue_from}, starting from zero")
        logger.info("*" * 40)


    # 移动模型到设备 (精度由模型内部逐层控制，不做全局转换)
    model = model.to(device=device)
        
    # 初始化日志
    logfile = None
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        logfile = os.path.join(args.save_dir, "main.log")
        with open(logfile, "w") as f:
            pass

    # 模型参数信息
    n_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    run_config = dict(vars(args))
    run_config.update({
        "max_lr": run_config.pop("lr"),
        "total_params_M": n_total_params / 1_000_000,
        "dataset": 'c4',
        "model": model_config.to_dict(),
        "world_size": world_size,
        "device": str(device),
    })

    # 进度条
    if global_rank == 0:
        pbar = tqdm(total=args.num_training_steps - update_step, desc="Update steps", ncols=80)
    
    # 优化器配置
    layer_wise_flag = False
    if 'galore' in args.optimizer.lower():
        galore_params = []
        target_modules_list = ["attn", "mlp"]
        for module_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not any(target_key in module_name for target_key in target_modules_list):
                continue
            galore_params.append(module.weight)
        id_galore_params = [id(p) for p in galore_params]
        regular_params = [p for p in model.parameters() if id(p) not in id_galore_params]
        param_groups = [
            {'params': regular_params}, 
            {'params': galore_params, 'rank': args.rank, 'update_proj_gap': args.update_proj_gap, 
             'scale': args.galore_scale, 'proj_type': args.proj_type}
        ]
    
    # 打印参数信息
    logger.info(f"\n{model}\n")
    logger.info(f"Total params: {sum(p.numel() for p in model.parameters()) / 1_000_000:.2f}M")
    logger.info(f"Trainable params: {sum(p.numel() for p in trainable_params) / 1_000_000:.2f}M")
    if 'galore' in args.optimizer.lower():
        logger.info(f"GaLore enabled params: {sum(p.numel() for p in galore_params) / 1_000_000:.2f}M")
    logger.info(f"Saving model to {args.save_dir} every {args.save_every} steps")
    
    # 初始化 wandb
    if global_rank == 0 and args.wandb:
        if not WANDB_AVAILABLE:
            logger.warning("wandb not installed, skipping wandb logging")
        else:
            model_name = os.path.basename(args.model_config).replace(".json", "")
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            run_name = args.wandb_run_name or f"gnmr_{model_name}_{timestamp}"
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=run_name,
                config=vars(args),
                dir=args.save_dir,
                tags=["gnmr", "fp16-fp32", model_name],
            )
            logger.info(f"Wandb initialized: project={args.wandb_project}, run={run_name}")
    
    # 初始化优化器
    if args.optimizer.lower() == "adam":
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == "galore_adamw":
        optimizer = GaLoreAdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(trainable_params, lr=args.lr, weight_decay=args.weight_decay, momentum=args.beta1)
    elif args.optimizer.lower() == "adafactor":
        args.beta1 = None if args.beta1 == 0.0 else args.beta1
        optimizer = transformers.optimization.Adafactor(
            trainable_params,
            lr=args.lr,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=args.beta1,
            weight_decay=args.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    elif args.optimizer.lower() == "galore_adafactor":
        args.beta1 = None if args.beta1 == 0.0 else args.beta1
        optimizer = GaLoreAdafactor(
            param_groups,
            lr=args.lr,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=args.beta1,
            weight_decay=args.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    elif args.optimizer.lower() == "adam8bit":
        optimizer = bnb.optim.Adam8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == "galore_adamw8bit":
        optimizer = GaLoreAdamW8bit(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == 'galore_adamw8bit_per_layer':
        optimizer_dict = {}
        for p in model.parameters():
            if p.requires_grad:
                if id(p) in id_galore_params:
                    optimizer_dict[p] = GaLoreAdamW8bit(
                        [{'params': [p], 'rank': args.rank, 'update_proj_gap': args.update_proj_gap * 2, 
                          'scale': args.galore_scale, 'proj_type': args.proj_type}], 
                        lr=args.lr, weight_decay=args.weight_decay
                    )
                else:
                    optimizer_dict[p] = bnb.optim.Adam8bit([p], lr=args.lr, weight_decay=args.weight_decay)

        scheduler_dict = {}
        for p in model.parameters():
            if p.requires_grad:
                scheduler_dict[p] = training_utils.get_scheculer(
                    optimizer=optimizer_dict[p],
                    scheduler_type=args.scheduler,
                    num_training_steps=args.num_training_steps * 2,
                    warmup_steps=args.warmup_steps * 2,
                    min_lr_ratio=args.min_lr_ratio,
                )

        def optimizer_hook(p):
            if p.grad is None: 
                return
            optimizer_dict[p].step()
            optimizer_dict[p].zero_grad()
            scheduler_dict[p].step()

        for p in model.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(optimizer_hook)
                
        layer_wise_flag = True
    else:
        raise ValueError(f"Optimizer {args.optimizer} not supported")

    # 初始化学习率调度器
    if not layer_wise_flag:
        scheduler = training_utils.get_scheculer(
            optimizer=optimizer,
            scheduler_type=args.scheduler,
            num_training_steps=args.num_training_steps,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
        )

    # 分布式训练配置
    if not args.single_gpu:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=True ,
        )
    
    # 初始化精度管理器（关键修改：使用字符串标识精度类型）
    precision_manager = PrecisionManager(model, args)

    # 训练循环初始化
    pad_idx = tokenizer.pad_token_id
    update_time = time.time()
    local_step = 0
    lossf = torch.tensor(0.0, dtype=torch.float32).to(device)
    # 确定模型精度类型
    if args.dtype in ["bf16", "bfloat16"]:
        model_dtype = torch.bfloat16
    elif args.dtype in ["fp16", "float16"]:
        model_dtype = torch.float16
    else:
        model_dtype = torch.float32
    
    # 注: 模型内部已处理精度转换 (FP32 计算, FP16 残差)
    # 不需要 GradScaler，因为 loss 在 FP32 计算
    
    setup_logging(logfile)

    # 训练主循环
    for batch_idx, batch in enumerate(dataloader):
        if global_step % 100 == 0:
            torch.cuda.empty_cache()

        global_step += 1
        local_step += 1

        if update_step > args.num_training_steps:
            logger.info(f"Reached max update steps ({args.num_training_steps}). Stopping.")
            print(f"Rank {global_rank} stopping training.")
            break

        # 处理batch
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        tokens_seen += (batch["input_ids"] != pad_idx).sum().item() * world_size

        # 前向计算 (模型内部逐层控制精度，不使用全局 autocast)
        loss = model(**batch, labels=labels).loss
        scaled_loss = loss / args.gradient_accumulation
        
        # 反向传播 (模型内部处理精度，不需要 GradScaler)
        scaled_loss.backward()

        lossf += loss.detach()

        # 梯度累积更新
        if local_step % args.gradient_accumulation == 0:
            if not layer_wise_flag:
                # 梯度裁剪 (可选)
                if args.grad_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            update_step += 1
            
            # 更新精度策略
            precision_manager.update_precision_policy()
            
            # 打印状态和 wandb 日志
            if global_rank == 0:
                precision_manager.print_precision_status(interval=50)
                pbar.update(1)
                
                # Wandb 训练日志 (与 CoMP 格式一致)
                if args.wandb and WANDB_AVAILABLE:
                    avg_loss = lossf.item() / (local_step if local_step > 0 else 1)
                    current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else args.lr
                    step_time = time.time() - update_time
                    wandb.log({
                        "train/loss": avg_loss,
                        "train/lr": current_lr,
                        "train/step_time": step_time,
                        "train/step": update_step,
                    }, step=update_step)

        # 中间评估已禁用，只在训练结束后进行最终评估

        # 保存模型
        if args.save_dir is not None and update_step % args.save_every == 0 and update_step > 0 and global_rank == 0:
            save_path = os.path.join(args.save_dir, f"step_{update_step}")
            os.makedirs(save_path, exist_ok=True)
            
            # 保存模型权重
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                torch.save(model.module.state_dict(), os.path.join(save_path, "pytorch_model.bin"))
            else:
                torch.save(model.state_dict(), os.path.join(save_path, "pytorch_model.bin"))
            
            # 保存训练状态
            training_state = {
                "global_step": global_step,
                "update_step": update_step,
                "tokens_seen": tokens_seen,
                "tokens_seen_before": tokens_seen_before,
            }
            with open(os.path.join(save_path, "training_state.json"), "w") as f:
                json.dump(training_state, f, indent=2)
            
            logger.info(f"Saved model to {save_path}")

    # 训练结束处理
    if global_rank == 0 and args.save_dir:
        precision_manager.export_precision_history(fmt="csv")
        precision_manager.gss_monitor.export_history(fmt="csv")
    
    # 最终评估
    if global_rank == 0:
        logger.info("=" * 50)
        logger.info("Training completed. Running final evaluation...")
        model.eval()
        eval_loss, eval_tokens = evaluate_model(
            model, preprocess_batched, pad_idx, global_rank, world_size, device, args.batch_size, model_dtype
        )
        logger.info(f"Final eval: loss {eval_loss:.4f} (evaluated on {eval_tokens / 1e6:.2f}M tokens)")
        
        # Wandb 最终评估日志
        if args.wandb and WANDB_AVAILABLE:
            wandb.log({
                "eval/final_loss": eval_loss,
                "eval/final_tokens": eval_tokens,
            })
    
    # 保存最终模型
    if global_rank == 0 and args.save_dir:
        final_path = os.path.join(args.save_dir, "final")
        os.makedirs(final_path, exist_ok=True)
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            torch.save(model.module.state_dict(), os.path.join(final_path, "pytorch_model.bin"))
        else:
            torch.save(model.state_dict(), os.path.join(final_path, "pytorch_model.bin"))
        logger.info(f"Final model saved to {final_path}")
    
    # 关闭 wandb
    if global_rank == 0 and args.wandb and WANDB_AVAILABLE:
        wandb.finish()
        logger.info("Wandb run finished")

    # 释放资源
    precision_manager.release()
    dist.destroy_process_group()

if __name__ == "__main__":
    import sys
    args = parse_args(sys.argv[1:])
    main(args)
