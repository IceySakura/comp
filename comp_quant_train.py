"""
comp_quant: 4-bit/8-bit 激活值量化训练脚本

论文设置 (Table 2 - activation quantization):
- High (高精度): 8-bit 量化
- Low (低精度): 4-bit 量化

三阶段训练流程（仿照 comp_train.py）:
1. Stage1: Epoch-based 收敛感知采样 (确定敏感算子)
2. Stage2: 简化 - 非敏感算子用 4-bit
3. Post-training: 使用最优精度计划进行完整训练

用法:
    # Stage1 + 训练 (完整流程)
    torchrun ... comp_quant_train.py --mode comp
    
    # 跳过 Stage1，使用默认分配
    torchrun ... comp_quant_train.py --mode comp --skip_stage1
    
    # Baseline 模式
    torchrun ... comp_quant_train.py --mode all_8bit
    torchrun ... comp_quant_train.py --mode all_4bit
"""

import os
import time
import json
import math
import random
import argparse
import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader

import transformers
from transformers import AutoConfig, AutoTokenizer
import datasets
import datasets.distributed

from tqdm import tqdm
from loguru import logger

# 使用 comp_quant 模块
from comp_quant.modeling_llama_quant import QuantLlamaForCausalLM, QuantLinear
from comp_quant.activation_quant import (
    PRECISION_HIGH, PRECISION_LOW, PRECISION_NONE,
    PRECISION_INT8, PRECISION_INT4
)

# 【调试】导入原始模型用于对比测试
from peft_pretraining.modeling_llama import LlamaForCausalLM as OriginalLlamaForCausalLM
USE_ORIGINAL_MODEL = False  # 切换到 True 使用原始模型测试

# 复用现有工具
from peft_pretraining import training_utils
from peft_pretraining.dataloader import PreprocessedIterableDataset

transformers.logging.set_verbosity_error()


# ============== Stage1 采样结果 ==============
@dataclass
class Stage1Result:
    """Stage1 采样结果"""
    baseline_loss: float
    baseline_time: float
    loss_threshold: float
    sample_results: List[dict]
    best_plan: Optional[dict] = None
    best_plan_name: str = ""
    
    def summary(self) -> str:
        valid_count = sum(1 for r in self.sample_results if r.get("is_valid", False))
        return (
            f"Stage1 Result:\n"
            f"  Baseline: loss={self.baseline_loss:.4f}, time={self.baseline_time:.1f}s\n"
            f"  Threshold: loss <= {self.loss_threshold:.4f}\n"
            f"  Valid plans: {valid_count}/{len(self.sample_results)}\n"
            f"  Best plan: {self.best_plan_name}"
        )


# ============== Stage1 采样器 ==============
class Stage1Sampler:
    """
    Stage1 采样器: 收敛感知采样
    
    算法 (类似 comp_train.py 的预设方案对比):
    1. 生成若干预设方案 (8-bit baseline, 全 4-bit, 混合方案等)
    2. 每套方案跑一个伪 epoch，记录 loss 和 time
    3. 选择满足 loss <= baseline * threshold 的最快方案
    
    预设方案:
    - Plan 1: 全 8-bit (baseline)
    - Plan 2: 全 4-bit
    - Plan 3: Attention 层 8-bit + MLP 层 4-bit
    - Plan 4: MLP 层 8-bit + Attention 层 4-bit
    - Plan 5: 前半层 8-bit + 后半层 4-bit
    - Plan 6: 交替 (奇数层 8-bit，偶数层 4-bit)
    """
    
    def __init__(
        self,
        model: nn.Module,
        dataloader,
        tokenizer,
        optimizer_fn,
        scheduler_fn,
        device,
        global_rank: int,
        world_size: int,
        gradient_accumulation: int,
        steps_per_epoch: int = 500,
        loss_threshold: float = 1.01,
        save_dir: str = None,
    ):
        self.model = model
        self.dataloader = dataloader
        self.tokenizer = tokenizer
        self.optimizer_fn = optimizer_fn
        self.scheduler_fn = scheduler_fn
        self.device = device
        self.global_rank = global_rank
        self.world_size = world_size
        self.gradient_accumulation = gradient_accumulation
        self.steps_per_epoch = steps_per_epoch
        self.loss_threshold = loss_threshold
        self.save_dir = save_dir
        
        # 获取模型层数
        raw_model = model.module if hasattr(model, 'module') else model
        self.num_layers = len(raw_model.model.layers)
        
        # 【关键】保存初始模型权重，用于每次采样前重置
        import copy
        self.initial_state_dict = copy.deepcopy(raw_model.state_dict())
        
        # 【调试】检查初始权重是否有 NaN
        if self.global_rank == 0:
            nan_params = []
            for name, param in raw_model.named_parameters():
                if torch.isnan(param).any() or torch.isinf(param).any():
                    nan_params.append(name)
            if nan_params:
                logger.error(f"  [ERROR] NaN/Inf in initial weights: {nan_params}")
            else:
                logger.info(f"  Initial weights check: OK (no NaN/Inf)")
            
            # 打印权重统计
            total_norm = 0.0
            for name, param in raw_model.named_parameters():
                param_norm = param.data.norm(2).item()
                total_norm += param_norm ** 2
            total_norm = total_norm ** 0.5
            logger.info(f"  Initial weight norm: {total_norm:.4f}")
        
        # 缓存数据
        self.cached_batches = []
        
        # 生成预设方案
        self.sample_plans = self._generate_sample_plans()
        
        logger.info(f"Stage1Sampler initialized:")
        logger.info(f"  - num_layers: {self.num_layers}")
        logger.info(f"  - steps_per_epoch: {steps_per_epoch}")
        logger.info(f"  - loss_threshold: {loss_threshold}")
        logger.info(f"  - num_plans: {len(self.sample_plans)}")
    
    def _generate_sample_plans(self) -> List[dict]:
        """
        生成 Stage1 的预设方案
        
        类似 comp_train.py 的 generate_stage1_sample_plans()
        """
        plans = []
        n = self.num_layers
        
        # Plan 1: 全 8-bit (baseline, 必须第一个)
        plans.append({
            "name": "8bit_baseline",
            "description": "全 8-bit 基准",
            "layer_precision": {i: PRECISION_INT8 for i in range(n)},
        })
        
        # Plan 2: 全 4-bit (最激进)
        plans.append({
            "name": "4bit_all",
            "description": "全 4-bit",
            "layer_precision": {i: PRECISION_INT4 for i in range(n)},
        })
        
        # Plan 3: Attention 层 8-bit, MLP 层 4-bit
        # 每层内: attn 保持 8-bit，mlp 可以 4-bit
        # 简化实现: 偶数层 8-bit (假设 attn 敏感)，奇数层 4-bit
        plans.append({
            "name": "attn_8bit_mlp_4bit",
            "description": "Attention 敏感 8-bit, MLP 4-bit (模拟: 偶数层 8-bit)",
            "layer_precision": {i: PRECISION_INT8 if i % 2 == 0 else PRECISION_INT4 for i in range(n)},
        })
        
        # Plan 4: MLP 8-bit, Attention 4-bit (反过来)
        plans.append({
            "name": "mlp_8bit_attn_4bit",
            "description": "MLP 敏感 8-bit, Attention 4-bit (模拟: 奇数层 8-bit)",
            "layer_precision": {i: PRECISION_INT8 if i % 2 == 1 else PRECISION_INT4 for i in range(n)},
        })
        
        # Plan 5: 前半层 8-bit, 后半层 4-bit
        half = n // 2
        plans.append({
            "name": "first_half_8bit",
            "description": f"前 {half} 层 8-bit, 后 {n - half} 层 4-bit",
            "layer_precision": {i: PRECISION_INT8 if i < half else PRECISION_INT4 for i in range(n)},
        })
        
        # Plan 6: 后半层 8-bit, 前半层 4-bit
        plans.append({
            "name": "last_half_8bit",
            "description": f"前 {half} 层 4-bit, 后 {n - half} 层 8-bit",
            "layer_precision": {i: PRECISION_INT4 if i < half else PRECISION_INT8 for i in range(n)},
        })
        
        # Plan 7: 首尾层 8-bit, 中间层 4-bit (首尾层通常更敏感)
        plans.append({
            "name": "first_last_8bit",
            "description": "首尾层 8-bit, 中间层 4-bit",
            "layer_precision": {i: PRECISION_INT8 if i == 0 or i == n - 1 else PRECISION_INT4 for i in range(n)},
        })
        
        # Plan 8: 只有第一层 8-bit (embedding 后第一层通常敏感)
        plans.append({
            "name": "first_only_8bit",
            "description": "仅第 0 层 8-bit, 其余 4-bit",
            "layer_precision": {i: PRECISION_INT8 if i == 0 else PRECISION_INT4 for i in range(n)},
        })
        
        return plans

    def _cache_data(self):
        """缓存训练数据"""
        if self.cached_batches:
            return
        
        num_batches = self.steps_per_epoch * self.gradient_accumulation
        pad_idx = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        
        if self.global_rank == 0:
            logger.info(f"  Caching {num_batches} batches for Stage1...")
            logger.info(f"  pad_token_id: {pad_idx}")
        
        data_iter = iter(self.dataloader)
        for i in range(num_batches):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dataloader)
                batch = next(data_iter)
            
            batch = {k: v.to(self.device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()
            labels[labels == pad_idx] = -100
            
            # 【调试】检查数据有效性
            if i == 0 and self.global_rank == 0:
                logger.debug(f"  Sample batch shape: {batch['input_ids'].shape}")
                logger.debug(f"  Input ids range: [{batch['input_ids'].min().item()}, {batch['input_ids'].max().item()}]")
                logger.debug(f"  Labels non-ignored count: {(labels != -100).sum().item()}")
            
            self.cached_batches.append({**batch, "labels": labels})
    
    def _reset_model_weights(self):
        """重置模型权重到初始状态"""
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        raw_model.load_state_dict(self.initial_state_dict)
    
    def _check_nan(self, tensor, name="tensor"):
        """检查张量是否包含 NaN 或 Inf"""
        if tensor is None:
            return False
        if isinstance(tensor, (int, float)):
            return math.isnan(tensor) or math.isinf(tensor)
        if torch.is_tensor(tensor):
            has_nan = torch.isnan(tensor).any().item()
            has_inf = torch.isinf(tensor).any().item()
            if has_nan or has_inf:
                if self.global_rank == 0:
                    logger.warning(f"  [NaN/Inf detected] {name}: nan={has_nan}, inf={has_inf}")
                return True
        return False
    
    def _check_gradients(self, model, step):
        """检查模型梯度是否有 NaN"""
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    if self.global_rank == 0:
                        grad_norm = param.grad.norm().item()
                        logger.warning(f"  [Step {step}] NaN/Inf gradient in {name}, norm={grad_norm}")
                    return True
        return False
    
    def _run_epoch(self, plan_name: str = "") -> tuple:
        """
        运行一个伪 epoch，返回 (loss, time)
        
        【关键修复】每次采样前重置模型权重，使用 train 模式实际训练
        这样各方案从相同起点评估，结果可比较。
        
        注意：BFloat16 不需要 GradScaler（BF16 有足够的动态范围）
        """
        model = self.model
        raw_model = model.module if hasattr(model, 'module') else model
        pad_idx = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        
        # 【关键】每次采样前重置模型权重到初始状态
        self._reset_model_weights()
        
        # 重新创建优化器和调度器
        optimizer = self.optimizer_fn()
        scheduler = self.scheduler_fn(optimizer, self.steps_per_epoch)
        
        # 注意：BFloat16 不需要 GradScaler，直接训练即可
        
        model.train()
        total_loss = 0.0
        num_batches = 0
        local_step = 0
        nan_detected = False
        
        start_time = time.time()
        
        for step in range(self.steps_per_epoch * self.gradient_accumulation):
            # 使用缓存的 batch（循环使用）
            batch = self.cached_batches[step % len(self.cached_batches)]
            
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            
            # 【调试】检查前向传播输出
            if self._check_nan(outputs.loss, f"loss at step {step}"):
                nan_detected = True
                if self.global_rank == 0:
                    # 打印更多调试信息
                    logger.warning(f"  [Step {step}] Forward pass produced NaN loss!")
                    logger.warning(f"  Input ids range: [{batch['input_ids'].min().item()}, {batch['input_ids'].max().item()}]")
                    if outputs.logits is not None:
                        logits_max = outputs.logits.abs().max().item()
                        logger.warning(f"  Logits max abs: {logits_max}")
                break
            
            loss = outputs.loss / self.gradient_accumulation
            
            # BFloat16 直接 backward，无需 GradScaler
            loss.backward()
            
            # 【调试】检查梯度
            if self._check_gradients(model, step):
                nan_detected = True
                if self.global_rank == 0:
                    logger.warning(f"  [Step {step}] NaN gradient detected, stopping epoch.")
                break
            
            local_step += 1
            
            if local_step % self.gradient_accumulation == 0:
                # 【调试】计算梯度范数（裁剪前）
                grad_norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                
                # 【调试】打印梯度信息（前几步）
                if num_batches < 5 and self.global_rank == 0:
                    logger.debug(f"    [{plan_name}] step {num_batches}, grad_norm_before_clip={grad_norm_before:.4f}")
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                current_loss = outputs.loss.detach().item()
                total_loss += current_loss
                num_batches += 1
                
                # 【调试】检查 loss 是否变成 NaN
                if math.isnan(current_loss) or math.isinf(current_loss):
                    nan_detected = True
                    if self.global_rank == 0:
                        logger.warning(f"  [Step {num_batches}] Loss became NaN/Inf after optimizer step!")
                    break
                
                # 每 50 步打印一次进度（更详细的日志，参考 comp_train.py）
                if num_batches % 50 == 0 and self.global_rank == 0:
                    avg = total_loss / num_batches
                    ppl = math.exp(avg) if avg < 100 else float('inf')
                    lr = scheduler.get_last_lr()[0]
                    step_time = (time.time() - start_time) / num_batches
                    logger.info(
                        f"    [{plan_name}] Step {num_batches}/{self.steps_per_epoch} | "
                        f"Loss: {avg:.4f} | PPL: {ppl:.2f} | LR: {lr:.2e} | "
                        f"Time/step: {step_time:.3f}s"
                    )
        
        elapsed = time.time() - start_time
        avg_loss = total_loss / max(num_batches, 1)
        
        # 如果检测到 NaN，返回 inf 以标记失败
        if nan_detected:
            avg_loss = float('inf')
        
        # 同步 loss
        if self.world_size > 1:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()
        
        if self.global_rank == 0:
            ppl = math.exp(avg_loss) if avg_loss < 100 else float('inf')
            tokens_per_sec = (num_batches * self.gradient_accumulation * 32 * 256) / elapsed if elapsed > 0 else 0  # 估算
            logger.info(
                f"    [{plan_name}] Final: Loss={avg_loss:.4f} | PPL={ppl:.2f} | "
                f"Time={elapsed:.1f}s | Steps={num_batches} | NaN={nan_detected}"
            )
        
        return avg_loss, elapsed
    
    def _set_layer_precision(self, layer_idx: int, precision: str):
        """设置特定层的精度"""
        if USE_ORIGINAL_MODEL:
            return
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        raw_model.model.layers[layer_idx].set_precision(precision)
    
    def _set_all_precision(self, precision: str):
        """设置所有层为同一精度"""
        if USE_ORIGINAL_MODEL:
            return
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        for layer in raw_model.model.layers:
            layer.set_precision(precision)
    
    def _apply_plan(self, plan: dict):
        """应用一个采样方案"""
        # 【调试】如果使用原始模型，跳过精度设置
        if USE_ORIGINAL_MODEL:
            return
        
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        layer_precision = plan["layer_precision"]
        
        for layer_idx, precision in layer_precision.items():
            raw_model.model.layers[layer_idx].set_precision(precision)
    
    def run(self) -> Stage1Result:
        """
        执行 Stage1 采样
        
        类似 comp_train.py 的 Stage1Sampler.run():
        1. 运行所有预设方案，每个方案跑一个伪 epoch
        2. 记录每个方案的 loss 和 time
        3. 选择满足收敛条件 (loss <= baseline * threshold) 且最快的方案
        """
        result = Stage1Result(
            baseline_loss=0.0,
            baseline_time=0.0,
            loss_threshold=0.0,
            sample_results=[],
        )
        
        if self.global_rank == 0:
            logger.info("=" * 60)
            logger.info("Stage1: Convergence-aware Sampling (4-bit/8-bit)")
            logger.info(f"  Testing {len(self.sample_plans)} preset plans")
            logger.info("=" * 60)
        
        # 缓存数据
        self._cache_data()
        
        # 运行所有预设方案
        for i, plan in enumerate(self.sample_plans):
            plan_name = plan["name"]
            plan_desc = plan["description"]
            
            if self.global_rank == 0:
                logger.info(f"\n[{i+1}/{len(self.sample_plans)}] Testing: {plan_name}")
                logger.info(f"  Description: {plan_desc}")
            
            # 应用当前方案
            self._apply_plan(plan)
            
            # 运行伪 epoch
            loss, elapsed = self._run_epoch(plan_name)
            
            # 记录结果
            plan_result = {
                "name": plan_name,
                "description": plan_desc,
                "loss": loss,
                "time": elapsed,
                "is_valid": False,  # 稍后根据 baseline 判断
                "layer_precision": {str(k): v for k, v in plan["layer_precision"].items()},
            }
            result.sample_results.append(plan_result)
            
            if self.global_rank == 0:
                ppl = math.exp(loss) if loss < 100 else float('inf')
                logger.info(f"  Result: Loss={loss:.4f} | PPL={ppl:.2f} | Time={elapsed:.1f}s")
            
            # 第一个方案是 baseline
            if i == 0:
                result.baseline_loss = loss
                result.baseline_time = elapsed
                result.loss_threshold = loss * self.loss_threshold
                if self.global_rank == 0:
                    baseline_ppl = math.exp(loss) if loss < 100 else float('inf')
                    logger.info(f"  [BASELINE] Loss={loss:.4f} | PPL={baseline_ppl:.2f} | Threshold={result.loss_threshold:.4f}")
        
        # 判断哪些方案有效
        for plan_result in result.sample_results:
            plan_result["is_valid"] = plan_result["loss"] <= result.loss_threshold
        
        # 选择最优方案：满足收敛条件且最快
        valid_plans = [r for r in result.sample_results if r["is_valid"]]
        
        if self.global_rank == 0:
            logger.info("\n" + "-" * 60)
            logger.info(f"Stage1 Summary: {len(valid_plans)}/{len(result.sample_results)} valid plans")
            logger.info("-" * 60)
            logger.info(f"{'Plan':<25} {'Loss':>10} {'PPL':>10} {'Time':>8} {'Valid':>6}")
            logger.info("-" * 60)
            for r in result.sample_results:
                ppl = math.exp(r['loss']) if r['loss'] < 100 else float('inf')
                valid_str = "✓" if r['is_valid'] else "✗"
                logger.info(f"{r['name']:<25} {r['loss']:>10.4f} {ppl:>10.2f} {r['time']:>7.1f}s {valid_str:>6}")
            logger.info("-" * 60)
        
        if valid_plans:
            # 按时间排序，选最快的
            best = min(valid_plans, key=lambda x: x["time"])
            result.best_plan = {int(k): v for k, v in best["layer_precision"].items()}
            result.best_plan_name = best["name"]
            
            # 统计 4-bit/8-bit 层数
            num_4bit = sum(1 for v in result.best_plan.values() if v == PRECISION_INT4)
            num_8bit = self.num_layers - num_4bit
            
            if self.global_rank == 0:
                best_ppl = math.exp(best['loss']) if best['loss'] < 100 else float('inf')
                logger.info(f"\n🏆 Best plan: {best['name']} (fastest valid)")
                logger.info(f"   • {num_8bit} layers @ 8-bit, {num_4bit} layers @ 4-bit")
                logger.info(f"   • Loss={best['loss']:.4f} | PPL={best_ppl:.2f} | Time={best['time']:.1f}s")
        else:
            # 没有有效方案，使用 baseline
            baseline = result.sample_results[0]
            result.best_plan = {int(k): v for k, v in baseline["layer_precision"].items()}
            result.best_plan_name = "8bit_baseline (fallback)"
            
            if self.global_rank == 0:
                logger.warning("No valid plan found, falling back to 8-bit baseline")
        
        # 保存结果
        if self.save_dir and self.global_rank == 0:
            os.makedirs(self.save_dir, exist_ok=True)
            with open(os.path.join(self.save_dir, "stage1_result.json"), "w") as f:
                json.dump({
                    "baseline_loss": result.baseline_loss,
                    "baseline_time": result.baseline_time,
                    "loss_threshold": result.loss_threshold,
                    "sample_results": result.sample_results,
                    "best_plan": {str(k): v for k, v in result.best_plan.items()},
                    "best_plan_name": result.best_plan_name,
                }, f, indent=2)
            logger.info(f"Stage1 results saved to {self.save_dir}")
        
        if self.global_rank == 0:
            logger.info("\n" + "=" * 60)
            logger.info("Stage1 Complete")
            logger.info(result.summary())
            logger.info("=" * 60)
        
        return result


# ============== 参数解析 ==============
def parse_args(args=None):
    parser = argparse.ArgumentParser(description="comp_quant training script")
    
    # 模型配置
    parser.add_argument("--model_config", type=str, required=True, help="模型配置路径")
    parser.add_argument("--continue_from", type=str, default=None, help="checkpoint 路径")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--num_training_steps", type=int, default=10000)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["linear", "cosine"])
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--grad_clipping", type=float, default=1.0)
    
    # 精度配置 (论文设置: 4-bit/8-bit)
    parser.add_argument("--mode", type=str, default="comp",
                        choices=["all_8bit", "all_4bit", "all_none", "comp"],
                        help="运行模式")
    parser.add_argument("--high_ratio", type=float, default=0.25,
                        help="默认高精度层比例 (仅 skip_stage1 时使用)")
    
    # Stage1 配置
    parser.add_argument("--skip_stage1", action="store_true",
                        help="跳过 Stage1 采样，使用默认分配")
    parser.add_argument("--steps_per_epoch", type=int, default=500,
                        help="Stage1 每个伪 epoch 的步数")
    parser.add_argument("--loss_threshold", type=float, default=1.01,
                        help="Stage1 收敛阈值 (1.01 = 允许 1% loss 增加)")
    parser.add_argument("--load_plan", type=str, default=None,
                        help="加载已有精度计划")
    
    # 数据
    parser.add_argument("--tokenized_data", type=str, default=None, help="预 tokenize 的数据路径")
    parser.add_argument("--data_path", type=str, default="allenai/c4")
    
    # 输出
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--save_every", type=int, default=5000)
    parser.add_argument("--eval_every", type=int, default=5000)
    parser.add_argument("--log_every", type=int, default=100)
    
    # 其他
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--single_gpu", action="store_true")
    
    args = parser.parse_args(args)
    
    # 计算 gradient_accumulation
    if args.total_batch_size is not None and args.gradient_accumulation is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        args.gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
    
    if args.gradient_accumulation is None:
        args.gradient_accumulation = 1
        
    return args


# ============== 工具函数 ==============
def setup_distributed():
    """初始化分布式训练"""
    if "LOCAL_RANK" not in os.environ:
        return 0, 0, 1, "cuda:0"
    
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)
    
    device = f"cuda:{local_rank}"
    return local_rank, global_rank, world_size, device


def load_data(args, tokenizer, global_rank, world_size, silent=False):
    """加载数据（参考 comp_train.py，使用 Map 数据集 + DistributedSampler）
    
    关键：使用 Map 数据集而不是 IterableDataset，这样可以多次迭代
    """
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    
    if args.tokenized_data and os.path.exists(args.tokenized_data):
        if not silent and global_rank == 0:
            logger.info(f"Loading pre-tokenized data from {args.tokenized_data}")
        data = datasets.load_from_disk(args.tokenized_data)
        
        if isinstance(data, datasets.DatasetDict):
            data = data["train"]
        
            if not silent and global_rank == 0:
                logger.info(f"  Loaded {len(data):,} samples")
        
        # 【关键】保持为 Map 数据集，不转为 IterableDataset
        # 使用 DistributedSampler 而不是 shard
        data = data.shuffle(seed=args.seed)
        
        return data
    
    # 流式数据集（远程加载）
    if not silent and global_rank == 0:
        logger.info(f"Loading data from {args.data_path} (streaming)")
    data = datasets.load_dataset(args.data_path, "en", split="train", streaming=True)
    data = data.shuffle(seed=args.seed)
    
    if not args.single_gpu and world_size > 1:
        data = datasets.distributed.split_dataset_by_node(data, rank=global_rank, world_size=world_size)
    
    return data


def create_dataloader(data, tokenizer, args, global_rank=0, world_size=1):
    """创建 DataLoader（参考 comp_train.py）"""
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    
    # 判断是 Map 数据集还是 Iterable 数据集
    is_map_dataset = hasattr(data, '__len__')
    
    if is_map_dataset:
        # Map 数据集：使用 DistributedSampler（可多次迭代）
        def collate_fn(batch):
            """处理 batch，支持已 tokenize 的数据"""
            input_ids_list = []
            attention_mask_list = []
            
            for item in batch:
                # 获取 input_ids
                input_ids = item["input_ids"]
                attention_mask = item.get("attention_mask")
                
                # 转换为 tensor
                if not isinstance(input_ids, torch.Tensor):
                    input_ids = torch.tensor(input_ids, dtype=torch.long)
                if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
                    attention_mask = torch.tensor(attention_mask, dtype=torch.long)
                
                # 截断或填充到 max_length
                max_len = args.max_length
                if len(input_ids) > max_len:
                    input_ids = input_ids[:max_len]
                    if attention_mask is not None:
                        attention_mask = attention_mask[:max_len]
                elif len(input_ids) < max_len:
                    pad_len = max_len - len(input_ids)
                    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                    input_ids = torch.cat([input_ids, torch.full((pad_len,), pad_id, dtype=torch.long)])
                    if attention_mask is not None:
                        attention_mask = torch.cat([attention_mask, torch.zeros(pad_len, dtype=torch.long)])
                
                if attention_mask is None:
                    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                    attention_mask = (input_ids != pad_id).long()
                
                input_ids_list.append(input_ids)
                attention_mask_list.append(attention_mask)
            
            return {
                "input_ids": torch.stack(input_ids_list),
                "attention_mask": torch.stack(attention_mask_list),
            }
        
        # 分布式采样器
        sampler = None
        if not args.single_gpu and world_size > 1:
            sampler = DistributedSampler(
                data,
                num_replicas=world_size,
                rank=global_rank,
                shuffle=True,
            )
            if global_rank == 0:
                logger.info(f"  Using DistributedSampler: {world_size} replicas")
        
        dataloader = DataLoader(
            data,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            collate_fn=collate_fn,
            num_workers=min(args.workers, 4),
            pin_memory=True,
            drop_last=True,
        )
    else:
        # Iterable 数据集：使用原来的 PreprocessedIterableDataset
        dataset = PreprocessedIterableDataset(data, tokenizer, batch_size=args.batch_size, max_length=args.max_length)
        dataloader = DataLoader(dataset, batch_size=None, num_workers=args.workers)
    
    return dataloader


# ============== 主函数 ==============
def main(args):
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # 分布式初始化
    local_rank, global_rank, world_size, device = setup_distributed()
    
    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 只让 rank 0 输出日志
    if global_rank != 0:
        logger.remove()
    else:
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            log_file = os.path.join(args.save_dir, f"train_{timestamp}.log")
            logger.add(log_file, rotation="100 MB")
            logger.info(f"Log file: {log_file}")
    
    logger.info("=" * 60)
    logger.info("comp_quant Training Script (4-bit/8-bit)")
    logger.info("=" * 60)
    logger.info(f"Global rank: {global_rank}, World size: {world_size}")
    logger.info(f"Device: {device}")
    logger.info(f"Mode: {args.mode}")
    
    # 打印配置
    logger.info("\nConfiguration:")
    for k, v in vars(args).items():
        logger.info(f"  {k}: {v}")
    
    # 加载 tokenizer
    # 使用 t5-base tokenizer，强制从本地缓存加载
    tokenizer = AutoTokenizer.from_pretrained(
        "t5-base", 
        model_max_length=args.max_length,
        local_files_only=True,  # 不联网，只用本地缓存
    )
    pad_idx = tokenizer.pad_token_id
    
    # 加载数据
    data = load_data(args, tokenizer, global_rank, world_size)
    dataloader = create_dataloader(data, tokenizer, args, global_rank, world_size)
    
    # 创建模型
    logger.info(f"\nLoading model config from {args.model_config}")
    config = AutoConfig.from_pretrained(args.model_config)
    
    # 【调试】使用开关选择模型
    if USE_ORIGINAL_MODEL:
        logger.info("[DEBUG] Using ORIGINAL LlamaForCausalLM (from peft_pretraining)")
        model = OriginalLlamaForCausalLM(config)
    else:
        logger.info("[DEBUG] Using QuantLlamaForCausalLM")
        model = QuantLlamaForCausalLM(config)
    
    # 模型移到设备（FP32）
    model = model.to(device=device)
    
    # ========== 关键修复：多 GPU 时同步模型参数 ==========
    # 分布式训练中，每个 GPU 独立初始化模型，参数不同！
    # 需要从 rank 0 广播参数到所有 GPU
    if world_size > 1:
        for param in model.parameters():
            dist.broadcast(param.data, src=0)
        logger.info("[Sync] Model parameters broadcasted from rank 0")
    
    # 模型参数统计
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params / 1e6:.2f}M")
    
    # =========================================
    # 精度配置
    # =========================================
    
    precision_plan = None
    
    if args.mode in ["all_8bit", "all_4bit", "all_none"]:
        # Baseline 模式
        logger.info(f"\n[Baseline Mode] Setting all layers to: {args.mode}")
        if args.mode == "all_8bit":
            model.set_all_8bit()
        elif args.mode == "all_4bit":
            model.set_all_4bit()
        else:
            model.set_all_none()
    
    elif args.mode == "comp":
        # CoMP 模式
        if args.load_plan:
            # 加载已有计划
            logger.info(f"\nLoading precision plan from {args.load_plan}")
            with open(args.load_plan, "r") as f:
                plan_data = json.load(f)
            precision_plan = {int(k): v for k, v in plan_data.get("best_plan", {}).items()}
        
        elif not args.skip_stage1:
            # =========================================
            # Stage 1: 收敛感知采样
            # =========================================
            logger.info("\n" + "=" * 60)
            logger.info("Stage 1: Convergence-aware Sampling")
            logger.info("=" * 60)
            
            # 优化器工厂 (Stage1 使用真实学习率，模拟 Post-training 前 N 步)
            # 参考 comp_train.py: 使用和 Post-training 相同的学习率
            stage1_lr = args.lr  # 使用真实学习率 (2e-3)
            logger.info(f"Stage1 learning rate: {stage1_lr} (same as post-training)")
            logger.info(f"Stage1 steps per plan: {args.steps_per_epoch}")
            
            def optimizer_fn():
                return torch.optim.AdamW(
                    model.parameters(), 
                    lr=stage1_lr, 
                    weight_decay=args.weight_decay,
                    eps=1e-8,
                )
            
            def scheduler_fn(optimizer, num_steps):
                # 模拟真实训练的 warmup 比例
                # Post-training: warmup_steps / num_training_steps = 1000 / 8400 ≈ 12%
                # Stage1 按相同比例: num_steps * 12% 
                warmup_ratio = args.warmup_steps / args.num_training_steps
                warmup = max(int(num_steps * warmup_ratio), 10)
                logger.info(f"  Stage1 scheduler: warmup={warmup}/{num_steps} steps ({warmup_ratio*100:.1f}%)")
                return training_utils.get_scheculer(
                    optimizer,
                    scheduler_type=args.scheduler,  # 使用和 Post-training 相同的 scheduler
                    num_training_steps=num_steps,
                    warmup_steps=warmup,
                    min_lr_ratio=args.min_lr_ratio,  # 使用相同的 min_lr_ratio
                )
            
            # 运行 Stage1
            stage1_sampler = Stage1Sampler(
                model=model,
                dataloader=dataloader,
                tokenizer=tokenizer,
                optimizer_fn=optimizer_fn,
                scheduler_fn=scheduler_fn,
                device=device,
                global_rank=global_rank,
                world_size=world_size,
                gradient_accumulation=args.gradient_accumulation,
                steps_per_epoch=args.steps_per_epoch,
                loss_threshold=args.loss_threshold,
                save_dir=args.save_dir,
            )
            
            stage1_result = stage1_sampler.run()
            precision_plan = stage1_result.best_plan
        
        else:
            # 跳过 Stage1，使用默认分配
            logger.info("\n[Skip Stage1] Using default allocation")
        
        # 应用精度计划（仅量化模型支持）
        if not USE_ORIGINAL_MODEL:
            if precision_plan:
                logger.info("\n[Applying Precision Plan]")
                for layer_idx, precision in precision_plan.items():
                    model.model.layers[layer_idx].set_precision(precision)
                
                num_8bit = sum(1 for v in precision_plan.values() if v == PRECISION_INT8)
                num_4bit = len(precision_plan) - num_8bit
                logger.info(f"  {num_8bit} layers @ 8-bit, {num_4bit} layers @ 4-bit")
            else:
                # 默认: 前 25% 层用 8-bit
                model.apply_comp_plan(high_ratio=args.high_ratio)
        else:
            logger.info("\n[Skip Precision Plan] Using original model (no quantization)")
    
    # 打印精度摘要（仅量化模型支持）
    if not USE_ORIGINAL_MODEL:
        precision_summary = model.get_precision_summary()
        logger.info(f"\nPrecision summary: {precision_summary}")
    else:
        logger.info("\nPrecision summary: N/A (original model)")
    
    # =========================================
    # Post-training: 完整训练
    # =========================================
    
    logger.info("\n" + "=" * 60)
    logger.info("Post-training with Optimal Precision Plan")
    logger.info("=" * 60)
    
    # 重新创建模型（清除 Stage1 状态）
    if args.mode == "comp" and not args.skip_stage1 and precision_plan:
        logger.info("Reinitializing model for post-training...")
        
        # 【调试】使用开关选择模型
        if USE_ORIGINAL_MODEL:
            model = OriginalLlamaForCausalLM(config)
        else:
            model = QuantLlamaForCausalLM(config)
        
        model = model.to(device=device)  # FP32
        
        # 同步模型参数（多 GPU）
        if world_size > 1:
            for param in model.parameters():
                dist.broadcast(param.data, src=0)
        
        # 重新应用精度计划（仅 QuantLlamaForCausalLM）
        if not USE_ORIGINAL_MODEL:
            for layer_idx, precision in precision_plan.items():
                model.model.layers[layer_idx].set_precision(precision)
    
    # 重新加载数据
    logger.info("Creating fresh dataloader for post-training...")
    data = load_data(args, tokenizer, global_rank, world_size, silent=True)
    dataloader = create_dataloader(data, tokenizer, args, global_rank, world_size)
    
    # 加载 checkpoint
    if args.continue_from:
        logger.info(f"Loading checkpoint from {args.continue_from}")
        checkpoint_path = os.path.join(args.continue_from, "pytorch_model.bin")
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
    
    # 激活 checkpointing
    if args.activation_checkpointing:
        model.gradient_checkpointing_enable()
    
    # 优化器
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    # 学习率调度器
    scheduler = training_utils.get_scheculer(
        optimizer=optimizer,
        scheduler_type=args.scheduler,
        num_training_steps=args.num_training_steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    
    # DDP 包装
    if not args.single_gpu and world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
    
    # 注意：BFloat16 不需要 GradScaler（BF16 动态范围足够大，不会梯度下溢）
    # GradScaler 仅用于 FP16 混合精度训练
    if global_rank == 0:
        logger.info("BFloat16 training (no GradScaler needed)")
    
    # 训练状态
    global_step = 0
    update_step = 0
    tokens_seen = 0
    accumulated_loss = 0.0
    
    # 创建保存目录
    if args.save_dir and global_rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "training_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        if precision_plan:
            with open(os.path.join(args.save_dir, "precision_plan.json"), "w") as f:
                json.dump({str(k): v for k, v in precision_plan.items()}, f, indent=2)
    
    # 进度条
    if global_rank == 0:
        pbar = tqdm(total=args.num_training_steps, desc="Training", ncols=100)
    
    logger.info("\nStarting training...")
    start_time = time.time()
    
    # NaN 检测辅助函数
    def check_for_nan(tensor, name):
        if tensor is None:
            return False
        if torch.is_tensor(tensor):
            has_nan = torch.isnan(tensor).any().item()
            has_inf = torch.isinf(tensor).any().item()
            if has_nan or has_inf:
                logger.warning(f"[NaN/Inf] {name}: nan={has_nan}, inf={has_inf}")
                return True
        return False
    
    nan_count = 0
    max_nan_before_stop = 10  # 连续 10 次 NaN 后停止
    
    # 训练循环（无限迭代，直到达到 num_training_steps）
    data_iter = iter(dataloader)
    while update_step < args.num_training_steps:
        # 获取下一个 batch，数据用完时重新开始
        try:
            batch = next(data_iter)
        except StopIteration:
            # 数据遍历完毕，重新开始
            if global_rank == 0:
                logger.info(f"[Epoch end] Restarting dataloader at step {update_step}")
            data_iter = iter(dataloader)
            batch = next(data_iter)
        
        global_step += 1
        
        # 准备数据
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        
        # 前向传播
        outputs = model(**batch, labels=labels)
        
        # 【调试】检查前向传播输出
        if check_for_nan(outputs.loss, f"loss at step {global_step}"):
            nan_count += 1
            if nan_count >= max_nan_before_stop:
                logger.error(f"Too many NaN losses ({nan_count}), stopping training!")
                break
            continue  # 跳过这个 batch
        
        loss = outputs.loss / args.gradient_accumulation
        
        # 反向传播（BFloat16 不需要 GradScaler）
        loss.backward()
        
        # 【调试】检查梯度
        grad_has_nan = False
        for name, param in model.named_parameters():
            if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                if global_rank == 0:
                    logger.warning(f"[Step {global_step}] NaN/Inf gradient in {name}")
                grad_has_nan = True
                break
        
        if grad_has_nan:
            optimizer.zero_grad()  # 清除坏的梯度
            nan_count += 1
            if nan_count >= max_nan_before_stop:
                logger.error(f"Too many NaN gradients ({nan_count}), stopping training!")
                break
            continue
        
        accumulated_loss += loss.item()
        tokens_seen += (batch["input_ids"] != pad_idx).sum().item() * world_size
        nan_count = 0  # 重置 NaN 计数
        
        # 梯度累积更新
        if global_step % args.gradient_accumulation == 0:
            # 【调试】打印梯度范数（前几步）
            if update_step < 5 and global_rank == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
                logger.debug(f"[Step {update_step}] Gradient norm before clip: {grad_norm:.4f}")
            
            # 梯度裁剪
            if args.grad_clipping > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clipping)
            
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            update_step += 1
            
            # 日志（参考 comp_train.py 格式）
            if global_rank == 0:
                pbar.update(1)
                
                if update_step % args.log_every == 0:
                    avg_loss = accumulated_loss * args.gradient_accumulation / args.log_every
                    perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - start_time
                    tokens_per_sec = tokens_seen / elapsed
                    step_time = elapsed / update_step if update_step > 0 else 0
                    
                    logger.info(
                        f"Step {update_step}/{args.num_training_steps} | "
                        f"Loss: {avg_loss:.4f} | PPL: {perplexity:.2f} | "
                        f"LR: {lr:.2e} | Speed: {tokens_per_sec/1e3:.1f}K tok/s | "
                        f"Time/step: {step_time:.2f}s"
                    )
                    accumulated_loss = 0.0
            
            # 保存
            if args.save_dir and args.save_every > 0 and update_step % args.save_every == 0 and global_rank == 0:
                save_path = os.path.join(args.save_dir, f"step_{update_step}")
                os.makedirs(save_path, exist_ok=True)
                
                save_model = model.module if hasattr(model, 'module') else model
                torch.save(save_model.state_dict(), os.path.join(save_path, "pytorch_model.bin"))
                logger.info(f"Saved checkpoint to {save_path}")
        
        # 清理缓存
        if global_step % 100 == 0:
            torch.cuda.empty_cache()
    
    # 训练结束
    if global_rank == 0:
        pbar.close()
    
    logger.info("\nTraining finished!")
    
    # 最终保存
    if args.save_dir and global_rank == 0:
        final_path = os.path.join(args.save_dir, "final")
        os.makedirs(final_path, exist_ok=True)
        
        save_model = model.module if hasattr(model, 'module') else model
        torch.save(save_model.state_dict(), os.path.join(final_path, "pytorch_model.bin"))
        
        logger.info(f"Saved final model to {final_path}")
    
    # 清理
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    main(args)
