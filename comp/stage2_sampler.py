"""
CoMP Stage2: Batch-based Performance Sampling

论文 Algorithm 2 逻辑:
1. 基于 Stage1 确定的精度计划 (收敛已保证)
2. 用 Stage1 算子位置作为"分割点"
3. 遍历相邻 Stage1 算子对:
   - 如果精度相同 → 中间算子保持相同精度
   - 如果精度不同 → 枚举中间算子的精度
4. 每个计划只运行单个 batch 进行性能采样
5. 选择性能最优的计划进入 Post-training

关键概念:
- Stage1 算子: 在 Stage1_OP_list 中，精度已由 Stage1 确定
- 非 Stage1 算子: 如 Embedding, lm_head, activation 等
- 分割点枚举: 基于相邻 Stage1 算子的精度关系决定中间算子精度
"""

import time
import os
import json
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from loguru import logger
from itertools import product

import torch
import torch.nn as nn
import torch.distributed as dist

from .precision_plan import PrecisionPlan, OpPrecision, OperatorInfo


@dataclass
class Stage2SampleResult:
    """Stage2 单次采样结果"""
    plan_name: str
    plan_string: str
    time_ms: float  # 毫秒级精度
    description: str = ""
    fp16_ratio: float = 0.0


@dataclass
class Stage2Result:
    """Stage2 最终结果"""
    stage1_plan_name: str
    sample_results: List[Stage2SampleResult] = field(default_factory=list)
    best_plan: Optional[PrecisionPlan] = None
    best_plan_name: str = ""
    best_time_ms: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "stage1_plan_name": self.stage1_plan_name,
            "sample_results": [
                {
                    "plan_name": r.plan_name,
                    "plan_string": r.plan_string,
                    "time_ms": r.time_ms,
                    "description": r.description,
                    "fp16_ratio": r.fp16_ratio,
                }
                for r in self.sample_results
            ],
            "best_plan_name": self.best_plan_name,
            "best_time_ms": self.best_time_ms,
        }
    
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class OperatorSegment:
    """算子段: 两个相邻 Stage1 算子之间的区域"""
    start_op: OperatorInfo  # 前一个 Stage1 算子
    end_op: OperatorInfo    # 后一个 Stage1 算子
    middle_ops: List[OperatorInfo]  # 中间的非 Stage1 算子
    
    # Stage1 算子精度是否相同
    same_precision: bool = True
    
    def __repr__(self):
        return (
            f"Segment({self.start_op.name} [{self.start_op.precision.value}] -> "
            f"{self.end_op.name} [{self.end_op.precision.value}], "
            f"middle={len(self.middle_ops)}, same_prec={self.same_precision})"
        )


class Stage2Sampler:
    """
    Stage2 采样器: Batch-based 性能采样
    
    实现论文 Algorithm 2:
    1. 解析 Stage1 计划，识别分割点
    2. 根据分割点规则生成采样计划
    3. 对每个计划进行批次级性能测试
    4. 选择最优计划
    """
    
    def __init__(
        self,
        model: nn.Module,
        stage1_plan: PrecisionPlan,
        dataloader,
        tokenizer,
        device: str = "cuda",
        global_rank: int = 0,
        world_size: int = 1,
        num_warmup_batches: int = 5,
        num_profile_batches: int = 10,
        save_dir: Optional[str] = None,
        max_enumeration_ops: int = 4,  # 最大枚举算子数 (防止组合爆炸)
    ):
        self.model = model
        self.stage1_plan = stage1_plan
        self.dataloader = dataloader
        self.tokenizer = tokenizer
        self.device = device
        self.global_rank = global_rank
        self.world_size = world_size
        self.num_warmup_batches = num_warmup_batches
        self.num_profile_batches = num_profile_batches
        self.save_dir = save_dir
        self.max_enumeration_ops = max_enumeration_ops
        
        # 分析 Stage1 计划
        self.stage1_ops = stage1_plan.get_stage1_operators()
        self.non_stage1_ops = stage1_plan.get_non_stage1_operators()
        
        # 构建算子段
        self.segments = self._build_segments()
        
        # 预缓存数据用于 profiling（避免流式数据集重复网络请求）
        self._cached_batches = self._cache_batches_for_profiling()
        
        logger.info(f"Stage2Sampler initialized:")
        logger.info(f"  - Stage1 ops (fixed): {len(self.stage1_ops)}")
        logger.info(f"  - Non-Stage1 ops (to enumerate): {len(self.non_stage1_ops)}")
        logger.info(f"  - Segments: {len(self.segments)}")
        logger.info(f"  - Cached batches for profiling: {len(self._cached_batches)}")
    
    def _cache_batches_for_profiling(self) -> List[Dict[str, torch.Tensor]]:
        """
        预缓存数据用于 profiling
        
        这样所有 plan 使用相同的数据进行公平比较，
        同时避免流式数据集的重复网络请求导致卡住
        """
        num_batches_needed = self.num_warmup_batches + self.num_profile_batches
        cached = []
        pad_idx = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        
        data_iter = iter(self.dataloader)
        for _ in range(num_batches_needed):
            try:
                batch = next(data_iter)
            except StopIteration:
                # 数据不够，重新开始
                data_iter = iter(self.dataloader)
                batch = next(data_iter)
            
            # 预处理并移动到 GPU
            batch = {k: v.to(self.device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()
            labels[labels == pad_idx] = -100
            batch["labels"] = labels
            cached.append(batch)
        
        return cached
    
    def _get_operator_order(self) -> List[OperatorInfo]:
        """
        获取算子的执行顺序
        
        基于 LLaMA 结构:
        embed_tokens -> [layer_0 ... layer_n] -> norm -> lm_head
        
        每层内部:
        input_layernorm -> attn (q,k,v,o) -> post_attn_layernorm -> mlp (gate,up,down)
        """
        # 按层和位置排序
        all_ops = list(self.stage1_plan.operators.values())
        
        def sort_key(op: OperatorInfo) -> Tuple:
            # 特殊算子放在首尾
            if "embed" in op.name.lower():
                return (-1, 0, op.name)
            if "lm_head" in op.name.lower():
                return (9999, 0, op.name)
            if op.layer_idx < 0 and "norm" in op.name.lower():
                # Final norm
                return (9998, 0, op.name)
            
            # 层内排序
            layer = op.layer_idx if op.layer_idx >= 0 else 0
            
            # 层内位置
            pos = 0
            if "input_layernorm" in op.name:
                pos = 0
            elif "q_proj" in op.name:
                pos = 1
            elif "k_proj" in op.name:
                pos = 2
            elif "v_proj" in op.name:
                pos = 3
            elif "o_proj" in op.name:
                pos = 4
            elif "post_attention_layernorm" in op.name:
                pos = 5
            elif "gate_proj" in op.name:
                pos = 6
            elif "up_proj" in op.name:
                pos = 7
            elif "down_proj" in op.name:
                pos = 8
            else:
                pos = 10
            
            return (layer, pos, op.name)
        
        return sorted(all_ops, key=sort_key)
    
    def _build_segments(self) -> List[OperatorSegment]:
        """
        构建算子段
        
        论文 Algorithm 2:
        用 Stage1 算子位置作为分割点，识别相邻 Stage1 算子之间的区域
        """
        ordered_ops = self._get_operator_order()
        segments = []
        
        # 找到所有 Stage1 算子的位置
        stage1_positions = []
        for i, op in enumerate(ordered_ops):
            if op.in_stage1_list:
                stage1_positions.append((i, op))
        
        if len(stage1_positions) < 2:
            logger.warning("Less than 2 Stage1 operators, Stage2 will have minimal effect")
            return segments
        
        # 构建相邻 Stage1 算子之间的段
        for idx in range(len(stage1_positions) - 1):
            start_pos, start_op = stage1_positions[idx]
            end_pos, end_op = stage1_positions[idx + 1]
            
            # 收集中间的非 Stage1 算子
            middle_ops = []
            for i in range(start_pos + 1, end_pos):
                if not ordered_ops[i].in_stage1_list:
                    middle_ops.append(ordered_ops[i])
            
            # 只有存在中间算子时才创建段
            if middle_ops:
                segment = OperatorSegment(
                    start_op=start_op,
                    end_op=end_op,
                    middle_ops=middle_ops,
                    same_precision=(start_op.precision == end_op.precision),
                )
                segments.append(segment)
        
        # 处理边界情况: embed_tokens 之前的算子
        if stage1_positions:
            first_pos, first_op = stage1_positions[0]
            if first_pos > 0:
                before_ops = [op for op in ordered_ops[:first_pos] if not op.in_stage1_list]
                if before_ops:
                    # 创建一个虚拟段
                    segments.insert(0, OperatorSegment(
                        start_op=first_op,  # 用第一个 Stage1 算子作为参考
                        end_op=first_op,
                        middle_ops=before_ops,
                        same_precision=True,
                    ))
        
        # 处理边界情况: 最后一个 Stage1 算子之后
        if stage1_positions:
            last_pos, last_op = stage1_positions[-1]
            if last_pos < len(ordered_ops) - 1:
                after_ops = [op for op in ordered_ops[last_pos + 1:] if not op.in_stage1_list]
                if after_ops:
                    segments.append(OperatorSegment(
                        start_op=last_op,
                        end_op=last_op,
                        middle_ops=after_ops,
                        same_precision=True,
                    ))
        
        return segments
    
    def _generate_sample_plans(self) -> List[Tuple[str, PrecisionPlan]]:
        """
        生成 Stage2 的采样计划
        
        论文 Algorithm 2 策略:
        1. 相邻 Stage1 算子精度相同 → 中间算子保持相同精度
        2. 相邻 Stage1 算子精度不同 → 枚举中间算子的精度组合
        
        简化实现:
        - 对于精度不同的段，只枚举关键组合 (全 FP16, 全 FP32, 跟随前/后)
        - 防止组合爆炸
        """
        plans = []
        
        # === Plan 0: Stage1 baseline (所有非 Stage1 算子跟随相邻 Stage1 算子) ===
        plan0 = self.stage1_plan.clone()
        for segment in self.segments:
            if segment.same_precision:
                # 相邻 Stage1 精度相同，中间算子保持相同
                for op in segment.middle_ops:
                    plan0.operators[op.name].precision = segment.start_op.precision
            else:
                # 精度不同，中间算子跟随前面的 Stage1 算子
                for op in segment.middle_ops:
                    plan0.operators[op.name].precision = segment.start_op.precision
        plans.append(("stage2_baseline_follow_prev", plan0))
        
        # === Plan 1: 所有非 Stage1 算子 FP16 ===
        plan1 = self.stage1_plan.clone()
        for op_name, op in plan1.operators.items():
            if not op.in_stage1_list:
                op.precision = OpPrecision.FP16
        plans.append(("non_stage1_all_fp16", plan1))
        
        # === Plan 2: 所有非 Stage1 算子 FP32 ===
        plan2 = self.stage1_plan.clone()
        for op_name, op in plan2.operators.items():
            if not op.in_stage1_list:
                op.precision = OpPrecision.FP32
        plans.append(("non_stage1_all_fp32", plan2))
        
        # === Plan 3: 精度不同段枚举 - 跟随后面 ===
        plan3 = self.stage1_plan.clone()
        for segment in self.segments:
            if segment.same_precision:
                for op in segment.middle_ops:
                    plan3.operators[op.name].precision = segment.start_op.precision
            else:
                # 跟随后面的 Stage1 算子
                for op in segment.middle_ops:
                    plan3.operators[op.name].precision = segment.end_op.precision
        plans.append(("stage2_follow_next", plan3))
        
        # === Plan 4-N: 对精度不同的段进行更细粒度枚举 ===
        different_segments = [s for s in self.segments if not s.same_precision]
        
        if different_segments:
            # 收集需要枚举的中间算子
            enumerable_ops = []
            for seg in different_segments:
                enumerable_ops.extend(seg.middle_ops)
            
            # 限制枚举数量
            if len(enumerable_ops) <= self.max_enumeration_ops:
                # 完整枚举
                for combo_idx, combo in enumerate(product([OpPrecision.FP16, OpPrecision.FP32], 
                                                          repeat=len(enumerable_ops))):
                    if combo_idx >= 8:  # 最多 8 个额外计划
                        break
                    
                    plan_n = self.stage1_plan.clone()
                    
                    # 应用精度相同段的规则
                    for segment in self.segments:
                        if segment.same_precision:
                            for op in segment.middle_ops:
                                plan_n.operators[op.name].precision = segment.start_op.precision
                    
                    # 应用枚举的精度
                    for op, prec in zip(enumerable_ops, combo):
                        plan_n.operators[op.name].precision = prec
                    
                    # 生成名称
                    prec_str = "".join("L" if p == OpPrecision.FP16 else "H" for p in combo)
                    plans.append((f"enum_{prec_str}", plan_n))
            
            else:
                logger.info(f"Too many enumerable ops ({len(enumerable_ops)}), using heuristic plans")
                
                # 启发式策略: 按层分组
                # Plan: 前半非 Stage1 算子 FP16，后半 FP32
                plan_half = self.stage1_plan.clone()
                half_point = len(enumerable_ops) // 2
                for i, op in enumerate(enumerable_ops):
                    if i < half_point:
                        plan_half.operators[op.name].precision = OpPrecision.FP16
                    else:
                        plan_half.operators[op.name].precision = OpPrecision.FP32
                # 精度相同段仍然保持相同
                for segment in self.segments:
                    if segment.same_precision:
                        for op in segment.middle_ops:
                            plan_half.operators[op.name].precision = segment.start_op.precision
                plans.append(("enum_first_half_fp16", plan_half))
        
        # === 特殊计划: Embedding 和 lm_head 探索 ===
        # 这些通常是关键算子
        special_ops = ["embed", "lm_head"]
        
        for special in special_ops:
            # 找到这个特殊算子
            target_op = None
            for op in self.non_stage1_ops:
                if special in op.name.lower():
                    target_op = op
                    break
            
            if target_op:
                # 尝试将其设为 FP16 (如果默认是 FP32)
                if target_op.precision == OpPrecision.FP32:
                    plan_special = self.stage1_plan.clone()
                    # 先应用基线规则
                    for segment in self.segments:
                        if segment.same_precision:
                            for op in segment.middle_ops:
                                plan_special.operators[op.name].precision = segment.start_op.precision
                        else:
                            for op in segment.middle_ops:
                                plan_special.operators[op.name].precision = segment.start_op.precision
                    # 然后覆盖特殊算子
                    plan_special.operators[target_op.name].precision = OpPrecision.FP16
                    plans.append((f"{special}_fp16", plan_special))
        
        logger.info(f"Generated {len(plans)} Stage2 sample plans")
        return plans
    
    def _profile_batch(self, precision_plan: PrecisionPlan) -> float:
        """
        对单个计划进行批次级性能分析
        
        使用预缓存的数据，所有 plan 使用相同数据进行公平比较
        
        Returns:
            平均每批次时间 (毫秒)
        """
        model = self.model
        
        # 应用精度计划
        self._apply_precision_plan(precision_plan)
        
        model.eval()
        
        # 使用预缓存的数据
        warmup_batches = self._cached_batches[:self.num_warmup_batches]
        profile_batches = self._cached_batches[self.num_warmup_batches:]
        
        # Warmup
        with torch.no_grad():
            for batch in warmup_batches:
                _ = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
        
        # 同步 CUDA
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Profile
        times = []
        with torch.no_grad():
            for batch in profile_batches:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                _ = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                end = time.perf_counter()
                times.append((end - start) * 1000)  # 转换为毫秒
        
        avg_time = sum(times) / len(times)
        
        # 多卡同步
        if self.world_size > 1:
            time_tensor = torch.tensor(avg_time, device=self.device)
            dist.all_reduce(time_tensor, op=dist.ReduceOp.AVG)
            avg_time = time_tensor.item()
        
        model.train()
        return avg_time
    
    def _apply_precision_plan(self, precision_plan: PrecisionPlan):
        """应用精度计划到模型"""
        if hasattr(self.model, 'module'):
            raw_model = self.model.module
        else:
            raw_model = self.model
        
        if not hasattr(raw_model, '_comp_precision_plan'):
            raw_model._comp_precision_plan = {}
        
        for op_name, op_info in precision_plan.operators.items():
            raw_model._comp_precision_plan[op_name] = op_info.precision.value
        
        fp16_ratio = precision_plan.count_fp16() / len(precision_plan.operators)
        raw_model._comp_use_autocast = fp16_ratio > 0.5
    
    def run(self) -> Stage2Result:
        """
        执行 Stage2 采样
        
        Returns:
            Stage2Result 包含最优精度计划
        """
        result = Stage2Result(stage1_plan_name=self.stage1_plan.to_string()[:50] + "...")
        
        if self.global_rank == 0:
            logger.info("=" * 50)
            logger.info("Stage2: Batch-based Performance Sampling")
            logger.info("=" * 50)
            
            # 显示段信息
            logger.info(f"\nOperator Segments Analysis:")
            for i, seg in enumerate(self.segments):
                logger.info(f"  Segment {i}: {seg}")
        
        # 生成采样计划
        sample_plans = self._generate_sample_plans()
        
        if self.global_rank == 0:
            logger.info(f"\nGenerated {len(sample_plans)} sample plans")
        
        best_time = float('inf')
        best_plan = None
        best_name = ""
        
        for i, (plan_name, precision_plan) in enumerate(sample_plans):
            fp16_count = precision_plan.count_fp16()
            total_ops = len(precision_plan.operators)
            fp16_ratio = fp16_count / total_ops if total_ops > 0 else 0
            
            if self.global_rank == 0:
                logger.info(f"\n  Profiling {i+1}/{len(sample_plans)}: {plan_name}")
                logger.info(f"    FP16 ops: {fp16_count}/{total_ops} ({fp16_ratio:.1%})")
            
            avg_time = self._profile_batch(precision_plan)
            
            sample_result = Stage2SampleResult(
                plan_name=plan_name,
                plan_string=precision_plan.to_string(),
                time_ms=avg_time,
                fp16_ratio=fp16_ratio,
            )
            result.sample_results.append(sample_result)
            
            if self.global_rank == 0:
                logger.info(f"    Avg time: {avg_time:.2f} ms/batch")
            
            if avg_time < best_time:
                best_time = avg_time
                best_plan = precision_plan
                best_name = plan_name
        
        # 记录最优结果
        result.best_plan = best_plan
        result.best_plan_name = best_name
        result.best_time_ms = best_time
        
        if self.global_rank == 0:
            logger.info("\n" + "-" * 40)
            logger.info(f"Best plan: {best_name}")
            logger.info(f"  Time: {best_time:.2f} ms/batch")
            if best_plan:
                logger.info(f"  {best_plan.summary()}")
        
        # 保存结果
        if self.save_dir and self.global_rank == 0:
            os.makedirs(self.save_dir, exist_ok=True)
            result.save(os.path.join(self.save_dir, "stage2_result.json"))
            if result.best_plan:
                result.best_plan.save(os.path.join(self.save_dir, "stage2_best_plan.json"))
            logger.info(f"\n  Results saved to {self.save_dir}")
        
        if self.global_rank == 0:
            logger.info("\n" + "=" * 50)
            logger.info("Stage2 Complete")
            logger.info("=" * 50)
        
        return result
