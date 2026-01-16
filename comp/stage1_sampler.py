"""
CoMP Stage1: Epoch-based Convergence-aware Sampling

论文 Algorithm 1 核心逻辑:
1. 首先用纯 FP32 运行一个 "伪 epoch" 作为 baseline，记录 loss_0
2. 对 Stage1_OP_list 中的算子进行精度组合枚举
   - 白名单算子 (Linear, Matmul): 检查 TC 条件后使用 FP16
   - 黑名单算子 (Norm, Softmax): 测试 FP16 是否影响收敛
3. 每个计划运行一个 "伪 epoch"，记录 loss_i 和 time_i
4. 筛选满足 loss_i <= loss_0 * 1.01 的计划
5. 从中选择运行时间最短的作为 Stage1 输出
"""

import time
import os
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger

import torch
import torch.nn as nn
import torch.distributed as dist

from .precision_plan import PrecisionPlan, OpPrecision, create_plan_from_model
from .stage1_config import (
    Stage1Config, 
    LLAMA_STAGE1_CONFIG,
    create_llama_stage1_config,
    get_stage1_op_config,
    generate_stage1_sample_plans,
    apply_sample_plan_to_precision_plan,
    TCCompatibility,
)


@dataclass
class SampleResult:
    """单次采样结果"""
    plan_name: str
    plan_string: str
    loss: float
    time_seconds: float
    is_valid: bool  # loss 是否在安全范围内
    description: str = ""
    fp16_ratio: float = 0.0
    speedup: float = 1.0  # 相对于 baseline 的加速比


@dataclass
class Stage1Result:
    """Stage1 最终结果"""
    baseline_loss: float
    baseline_time: float
    loss_threshold: float  # loss_0 * 1.01
    sample_results: List[SampleResult] = field(default_factory=list)
    best_plan: Optional[PrecisionPlan] = None
    best_plan_name: str = ""
    tc_summary: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "baseline_loss": self.baseline_loss,
            "baseline_time": self.baseline_time,
            "loss_threshold": self.loss_threshold,
            "tc_summary": self.tc_summary,
            "sample_results": [
                {
                    "plan_name": r.plan_name,
                    "plan_string": r.plan_string,
                    "loss": r.loss,
                    "time_seconds": r.time_seconds,
                    "is_valid": r.is_valid,
                    "description": r.description,
                    "fp16_ratio": r.fp16_ratio,
                    "speedup": r.speedup,
                }
                for r in self.sample_results
            ],
            "best_plan_name": self.best_plan_name,
        }
    
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def summary(self) -> str:
        """返回结果摘要"""
        valid_count = sum(1 for r in self.sample_results if r.is_valid)
        return (
            f"Stage1 Result:\n"
            f"  Baseline: loss={self.baseline_loss:.4f}, time={self.baseline_time:.1f}s\n"
            f"  Threshold: loss <= {self.loss_threshold:.4f}\n"
            f"  Valid plans: {valid_count}/{len(self.sample_results)}\n"
            f"  Best: {self.best_plan_name}"
        )


class Stage1Sampler:
    """
    Stage1 采样器: Epoch-based 收敛感知采样
    
    使用方法:
        config = create_llama_stage1_config(model_config)
        sampler = Stage1Sampler(model, config, dataloader, ...)
        result = sampler.run()
        best_plan = result.best_plan
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Stage1Config,
        dataloader,
        tokenizer,
        optimizer_fn,  # 返回 optimizer 的函数
        scheduler_fn,  # 返回 scheduler 的函数
        device: str = "cuda",
        global_rank: int = 0,
        world_size: int = 1,
        gradient_accumulation: int = 1,
        save_dir: Optional[str] = None,
        model_config = None,  # 用于 TC 检查
    ):
        self.model = model
        self.config = config
        self.dataloader = dataloader
        self.tokenizer = tokenizer
        self.optimizer_fn = optimizer_fn
        self.scheduler_fn = scheduler_fn
        self.device = device
        self.global_rank = global_rank
        self.world_size = world_size
        self.gradient_accumulation = gradient_accumulation
        self.save_dir = save_dir
        
        # 获取原始模型
        if hasattr(model, 'module'):
            raw_model = model.module
        else:
            raw_model = model
        
        # 【关键】保存初始模型权重，用于每次采样前重置
        import copy
        self.initial_state_dict = copy.deepcopy(raw_model.state_dict())
        
        # 获取层数
        if hasattr(raw_model, 'model') and hasattr(raw_model.model, 'layers'):
            self.num_layers = len(raw_model.model.layers)
        elif hasattr(raw_model, 'layers'):
            self.num_layers = len(raw_model.layers)
        else:
            raise ValueError("Cannot determine number of layers")
        
        # TC 兼容性检查
        if model_config is not None and config.tc_compat is None:
            config.tc_compat = TCCompatibility.from_config(model_config)
        
        self.tc_compat = config.tc_compat
        
        # 创建初始精度计划 (全 FP32)
        stage1_op_config = get_stage1_op_config(config)
        self.base_precision_plan = create_plan_from_model(raw_model, stage1_op_config)
        
        logger.info(f"Stage1Sampler initialized:")
        logger.info(f"  - num_layers: {self.num_layers}")
        logger.info(f"  - total operators: {len(self.base_precision_plan.operators)}")
        logger.info(f"  - stage1 operators: {len(self.base_precision_plan.get_stage1_operators())}")
        logger.info(f"  - non-stage1 operators: {len(self.base_precision_plan.get_non_stage1_operators())}")
        logger.info(f"  - steps_per_epoch: {config.steps_per_epoch}")
        logger.info(f"  - loss_threshold: {config.loss_threshold}")
        
        if self.tc_compat:
            logger.info(f"\n{self.tc_compat.summary()}")
        
        # 【关键】预缓存数据，避免流式数据集重复网络请求
        self._cached_batches = self._cache_batches_for_sampling()
        logger.info(f"  - cached batches: {len(self._cached_batches)}")
    
    def _cache_batches_for_sampling(self) -> List[Dict[str, torch.Tensor]]:
        """
        预缓存足够的数据用于所有 plan 的采样
        
        这样每个 plan 使用相同的数据进行公平比较，
        同时避免流式数据集的重复网络请求导致超时
        """
        num_batches_needed = self.config.steps_per_epoch * self.gradient_accumulation
        cached = []
        pad_idx = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        
        if self.global_rank == 0:
            logger.info(f"  Caching {num_batches_needed} batches for Stage1 sampling...")
        
        data_iter = iter(self.dataloader)
        for i in range(num_batches_needed):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dataloader)
                batch = next(data_iter)
            
            # 预处理并移动到 GPU
            batch = {k: v.to(self.device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()
            labels[labels == pad_idx] = -100
            batch["labels"] = labels
            cached.append(batch)
        
        return cached
    
    def _reset_model_weights(self):
        """重置模型权重到初始状态"""
        if hasattr(self.model, 'module'):
            raw_model = self.model.module
        else:
            raw_model = self.model
        raw_model.load_state_dict(self.initial_state_dict)
    
    def _run_epoch(
        self, 
        precision_plan: PrecisionPlan, 
        plan_name: str
    ) -> Tuple[float, float]:
        """
        运行一个 "伪 epoch" 并返回 (平均 loss, 运行时间)
        
        Args:
            precision_plan: 当前精度计划
            plan_name: 计划名称 (用于日志)
        
        Returns:
            (avg_loss, elapsed_time)
        """
        model = self.model
        pad_idx = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        
        # 【关键修复】每次采样前重置模型权重到初始状态
        self._reset_model_weights()
        
        # 应用精度计划到模型
        self._apply_precision_plan(precision_plan)
        
        # 重置优化器和调度器
        optimizer = self.optimizer_fn()
        scheduler = self.scheduler_fn(optimizer, self.config.steps_per_epoch)
        
        # 【关键】创建 GradScaler 用于混合精度训练
        scaler = torch.cuda.amp.GradScaler()
        
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        start_time = time.time()
        
        # 【优化】使用预缓存的数据，避免流式数据集重复网络请求
        local_step = 0
        
        for step in range(self.config.steps_per_epoch * self.gradient_accumulation):
            # 使用缓存的 batch（循环使用）
            batch = self._cached_batches[step % len(self._cached_batches)]
            
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )
            loss = outputs.loss / self.gradient_accumulation
            
            # 使用 GradScaler 进行 loss scaling
            scaler.scale(loss).backward()
            
            local_step += 1
            
            if local_step % self.gradient_accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                
                total_loss += outputs.loss.detach().item()
                num_batches += 1
                
                # 每 100 步打印一次进度
                if num_batches % 100 == 0 and self.global_rank == 0:
                    avg = total_loss / num_batches
                    logger.debug(f"    [{plan_name}] step {num_batches}/{self.config.steps_per_epoch}, loss={avg:.4f}")
        
        elapsed_time = time.time() - start_time
        avg_loss = total_loss / max(num_batches, 1)
        
        # 多卡同步 loss
        if self.world_size > 1:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()
        
        if self.global_rank == 0:
            logger.info(f"    [{plan_name}] loss={avg_loss:.4f}, time={elapsed_time:.1f}s")
        
        return avg_loss, elapsed_time
    
    def _apply_precision_plan(self, precision_plan: PrecisionPlan):
        """
        将精度计划应用到模型
        
        【修复】调用各模块的 set_precision() 方法真正改变计算精度
        """
        if hasattr(self.model, 'module'):
            raw_model = self.model.module
        else:
            raw_model = self.model
        
        # 【关键修复】调用模型的 apply_precision_plan 方法
        # 这会真正调用各个 CoMPLinear/CoMPRMSNorm 的 set_precision()
        raw_model.apply_precision_plan(precision_plan)
    
    def run(self) -> Stage1Result:
        """
        执行 Stage1 采样
        
        Returns:
            Stage1Result 包含最优精度计划
        """
        result = Stage1Result(
            baseline_loss=0.0, 
            baseline_time=0.0,
            loss_threshold=0.0,
            tc_summary=self.tc_compat.summary() if self.tc_compat else ""
        )
        
        if self.global_rank == 0:
            logger.info("=" * 60)
            logger.info("Stage1: Epoch-based Convergence-aware Sampling")
            logger.info("=" * 60)
        
        # Step 1: 运行 FP32 baseline
        if self.global_rank == 0:
            logger.info("\n[Step 1] Running FP32 baseline...")
        
        baseline_plan = self.base_precision_plan.clone()
        baseline_plan.set_all_precision(OpPrecision.FP32)
        
        baseline_loss, baseline_time = self._run_epoch(baseline_plan, "FP32 Baseline")
        result.baseline_loss = baseline_loss
        result.baseline_time = baseline_time
        
        # 收敛阈值
        loss_threshold = baseline_loss * self.config.loss_threshold
        result.loss_threshold = loss_threshold
        
        if self.global_rank == 0:
            logger.info(f"\n  Baseline Results:")
            logger.info(f"    loss_0 = {baseline_loss:.4f}")
            logger.info(f"    time_0 = {baseline_time:.1f}s")
            logger.info(f"    loss_threshold = loss_0 × {self.config.loss_threshold} = {loss_threshold:.4f}")
        
        # Step 2: 遍历采样计划
        if self.global_rank == 0:
            logger.info("\n[Step 2] Sampling precision plans...")
        
        sample_plans = generate_stage1_sample_plans(
            self.config, 
            self.num_layers,
            full_enumeration=True
        )
        
        if self.global_rank == 0:
            logger.info(f"  Generated {len(sample_plans)} sample plans\n")
        
        valid_results = []
        
        for i, sample_plan in enumerate(sample_plans):
            # 跳过 baseline (已经运行过)
            if sample_plan["name"] == "fp32_baseline":
                continue
            
            if self.global_rank == 0:
                logger.info(f"  [{i+1}/{len(sample_plans)}] {sample_plan['name']}")
                logger.info(f"    Description: {sample_plan['description']}")
            
            # 创建精度计划
            precision_plan = self.base_precision_plan.clone()
            apply_sample_plan_to_precision_plan(
                sample_plan, 
                precision_plan, 
                self.num_layers,
                self.config
            )
            
            # 统计 FP16 比例
            fp16_count = precision_plan.count_fp16()
            total_ops = len(precision_plan.operators)
            fp16_ratio = fp16_count / total_ops if total_ops > 0 else 0
            
            if self.global_rank == 0:
                logger.info(f"    FP16 ops: {fp16_count}/{total_ops} ({fp16_ratio:.1%})")
            
            # 运行采样
            loss, elapsed = self._run_epoch(precision_plan, sample_plan['name'])
            
            # 检查是否满足收敛条件
            is_valid = loss <= loss_threshold
            speedup = baseline_time / elapsed if elapsed > 0 else 1.0
            
            sample_result = SampleResult(
                plan_name=sample_plan['name'],
                plan_string=precision_plan.to_string(),
                loss=loss,
                time_seconds=elapsed,
                is_valid=is_valid,
                description=sample_plan['description'],
                fp16_ratio=fp16_ratio,
                speedup=speedup,
            )
            result.sample_results.append(sample_result)
            
            if is_valid:
                valid_results.append((sample_result, precision_plan))
                if self.global_rank == 0:
                    logger.info(f"    ✓ VALID: loss={loss:.4f} <= {loss_threshold:.4f}, speedup={speedup:.2f}x")
            else:
                if self.global_rank == 0:
                    logger.info(f"    ✗ INVALID: loss={loss:.4f} > {loss_threshold:.4f}")
            
            if self.global_rank == 0:
                logger.info("")
        
        # Step 3: 选择最优计划
        if self.global_rank == 0:
            logger.info("\n[Step 3] Selecting best plan...")
            logger.info(f"  Valid plans: {len(valid_results)}/{len(sample_plans)-1}")
        
        if not valid_results:
            # 所有计划都不满足收敛条件，回退到 FP32
            if self.global_rank == 0:
                logger.warning("  ⚠ No valid plan found, falling back to FP32 baseline")
            result.best_plan = baseline_plan
            result.best_plan_name = "fp32_baseline"
        else:
            # 选择时间最短的有效计划
            valid_results.sort(key=lambda x: x[0].time_seconds)
            best_result, best_plan = valid_results[0]
            result.best_plan = best_plan
            result.best_plan_name = best_result.plan_name
            
            if self.global_rank == 0:
                logger.info(f"\n  ★ Best plan: {best_result.plan_name}")
                logger.info(f"    Loss: {best_result.loss:.4f} (threshold: {loss_threshold:.4f})")
                logger.info(f"    Time: {best_result.time_seconds:.1f}s")
                logger.info(f"    Speedup: {best_result.speedup:.2f}x vs baseline")
                logger.info(f"    FP16 ratio: {best_result.fp16_ratio:.1%}")
                
                # 显示其他有效计划供参考
                if len(valid_results) > 1:
                    logger.info(f"\n  Other valid plans (sorted by time):")
                    for r, _ in valid_results[1:5]:  # 最多显示 4 个
                        logger.info(f"    - {r.plan_name}: loss={r.loss:.4f}, time={r.time_seconds:.1f}s, speedup={r.speedup:.2f}x")
        
        # 保存结果
        if self.save_dir and self.global_rank == 0:
            os.makedirs(self.save_dir, exist_ok=True)
            result.save(os.path.join(self.save_dir, "stage1_result.json"))
            if result.best_plan:
                result.best_plan.save(os.path.join(self.save_dir, "stage1_best_plan.json"))
            logger.info(f"\n  Results saved to {self.save_dir}")
        
        if self.global_rank == 0:
            logger.info("\n" + "=" * 60)
            logger.info("Stage1 Complete")
            logger.info(result.summary())
            logger.info("=" * 60)
        
        return result
