"""
CoMP Stage1 OP List 配置

根据论文 Table 1:
- 白名单 (倾向 FP16): Conv2d, Linear, Matmul, ReLU
- 黑名单 (倾向 FP32, 但尝试转 FP16): Layer_norm, Softmax

LLaMA 模型中的映射:
- Linear: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Norm: input_layernorm, post_attention_layernorm, norm (final)
- Matmul: attention score (Q @ K^T), attention output (score @ V)
- 无 Conv2d (LLaMA 不使用卷积)
- 无 ReLU (LLaMA 使用 SiLU, 不在 Stage1 list)

TC (Tensor Core) 要求:
- 维度必须是 8 的倍数
- 论文: "the dimension of the linear layer must be a multiple of 8"
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from itertools import product
from loguru import logger


@dataclass
class TCCompatibility:
    """Tensor Core 兼容性检查结果"""
    hidden_size: int
    intermediate_size: int
    num_heads: int
    head_dim: int
    
    # 各算子是否满足 TC 条件
    linear_qkvo: bool = False  # Q/K/V/O projection
    linear_mlp: bool = False   # gate/up/down projection
    attention_matmul: bool = False  # attention score/output
    
    @classmethod
    def from_config(cls, config) -> "TCCompatibility":
        """从模型配置创建"""
        hidden_size = getattr(config, 'hidden_size', 0)
        intermediate_size = getattr(config, 'intermediate_size', 0)
        num_heads = getattr(config, 'num_attention_heads', 0)
        head_dim = hidden_size // num_heads if num_heads > 0 else 0
        
        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            head_dim=head_dim,
            linear_qkvo=(hidden_size % 8 == 0),
            linear_mlp=(hidden_size % 8 == 0 and intermediate_size % 8 == 0),
            attention_matmul=(head_dim % 8 == 0),
        )
    
    def check_op(self, op_name: str) -> bool:
        """检查特定算子是否满足 TC 条件"""
        if any(x in op_name for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            return self.linear_qkvo
        elif any(x in op_name for x in ["gate_proj", "up_proj", "down_proj"]):
            return self.linear_mlp
        elif "attn" in op_name.lower() and "matmul" in op_name.lower():
            return self.attention_matmul
        # Norm 不需要 TC 检查
        return True
    
    def summary(self) -> str:
        return (
            f"TC Compatibility:\n"
            f"  hidden_size={self.hidden_size} (÷8={self.hidden_size % 8 == 0})\n"
            f"  intermediate_size={self.intermediate_size} (÷8={self.intermediate_size % 8 == 0})\n"
            f"  head_dim={self.head_dim} (÷8={self.head_dim % 8 == 0})\n"
            f"  linear_qkvo: {self.linear_qkvo}\n"
            f"  linear_mlp: {self.linear_mlp}\n"
            f"  attention_matmul: {self.attention_matmul}"
        )


@dataclass
class Stage1Config:
    """Stage1 采样配置"""
    
    # Stage1 OP List - 需要在 Stage1 进行采样的算子
    # 白名单: 这些算子默认倾向使用 FP16 (如果满足 TC 条件)
    whitelist_ops: Dict[str, List[str]] = field(default_factory=dict)
    
    # 黑名单: 这些算子默认使用 FP32，但会尝试转换为 FP16
    blacklist_ops: Dict[str, List[str]] = field(default_factory=dict)
    
    # TC 兼容性检查
    tc_compat: Optional[TCCompatibility] = None
    
    # 收敛判据
    loss_threshold: float = 1.01  # loss_i < loss_0 * threshold 视为安全
    
    # 采样配置
    steps_per_epoch: int = 5000   # 每个 "伪 epoch" 的 step 数
    max_sample_epochs: int = 10   # 最大采样 epoch 数
    
    # 采样策略控制
    enable_layer_grouping: bool = True  # 是否启用按层分组策略
    layer_group_sizes: List[int] = field(default_factory=lambda: [2, 4])  # 层分组大小


# LLaMA 模型的默认配置
def create_llama_stage1_config(
    model_config=None,
    loss_threshold: float = 1.01,
    steps_per_epoch: int = 500,
) -> Stage1Config:
    """
    创建 LLaMA 的 Stage1 配置
    
    Args:
        model_config: 模型配置 (用于 TC 检查)
        loss_threshold: 收敛阈值
        steps_per_epoch: 每伪 epoch 的步数
    """
    config = Stage1Config(
        whitelist_ops={
            "linear": [
                "q_proj",      # Query projection
                "k_proj",      # Key projection  
                "v_proj",      # Value projection
                "o_proj",      # Output projection
                "gate_proj",   # MLP gate
                "up_proj",     # MLP up
                "down_proj",   # MLP down
            ],
        },
        blacklist_ops={
            "norm": [
                "input_layernorm",        # Attention 前的 RMSNorm
                "post_attention_layernorm", # MLP 前的 RMSNorm
                "norm",                    # Final RMSNorm
            ],
        },
        loss_threshold=loss_threshold,
        steps_per_epoch=steps_per_epoch,
    )
    
    # TC 检查
    if model_config is not None:
        config.tc_compat = TCCompatibility.from_config(model_config)
        logger.info(config.tc_compat.summary())
    
    return config


# 保持向后兼容
LLAMA_STAGE1_CONFIG = Stage1Config(
    whitelist_ops={
        "linear": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
    blacklist_ops={
        "norm": [
            "input_layernorm", "post_attention_layernorm", "norm",
        ],
    },
    loss_threshold=1.01,
    steps_per_epoch=5000,
)


def get_stage1_op_config(config: Stage1Config) -> Dict[str, List[str]]:
    """
    合并白名单和黑名单，返回完整的 Stage1 OP List
    
    Returns:
        Dict: {"linear": [...], "norm": [...], ...}
    """
    merged = {}
    
    for op_type, ops in config.whitelist_ops.items():
        merged[op_type] = ops.copy()
    
    for op_type, ops in config.blacklist_ops.items():
        if op_type in merged:
            merged[op_type].extend(ops)
        else:
            merged[op_type] = ops.copy()
    
    return merged


def get_default_precision_for_op(
    op_name: str, 
    config: Stage1Config,
    check_tc: bool = True
) -> str:
    """
    获取算子的默认精度倾向
    
    Args:
        op_name: 算子名称
        config: Stage1 配置
        check_tc: 是否检查 TC 条件
    
    Returns:
        "fp16" 或 "fp32"
    """
    # 检查白名单
    for op_type, ops in config.whitelist_ops.items():
        for op in ops:
            if op in op_name:
                # 白名单算子默认 FP16，但需要检查 TC 条件
                if check_tc and config.tc_compat is not None:
                    if not config.tc_compat.check_op(op_name):
                        logger.debug(f"Op {op_name} falls back to FP32 due to TC incompatibility")
                        return "fp32"
                return "fp16"
    
    # 检查黑名单
    for op_type, ops in config.blacklist_ops.items():
        for op in ops:
            if op in op_name:
                return "fp32"
    
    # 默认 FP32 (保守策略)
    return "fp32"


@dataclass
class Stage1SamplePlan:
    """Stage1 采样计划"""
    name: str
    description: str
    
    # 算子类型级精度设置
    linear_precision: str  # "fp16" | "fp32" | "tc_aware"
    norm_precision: str    # "fp16" | "fp32" | "mixed"
    
    # 按层分组策略 (仅对 norm 生效)
    layer_strategy: str = "all"  # "all" | "first_half" | "last_half" | "alternating" | "gradual"
    
    # 特定层覆盖
    layer_overrides: Dict[int, Dict[str, str]] = field(default_factory=dict)


def generate_stage1_sample_plans(
    config: Stage1Config, 
    num_layers: int,
    full_enumeration: bool = True
) -> List[Dict]:
    """
    生成 Stage1 的采样计划
    
    论文方法:
    1. 对 Stage1_OP_list 中的算子进行精度组合枚举
    2. 白名单算子 (Linear): 检查 TC 条件后决定是否 FP16
    3. 黑名单算子 (Norm): 需要实际测试 FP16 是否导致收敛问题
    4. 可选按层分组策略
    
    Args:
        config: Stage1 配置
        num_layers: 模型层数
        full_enumeration: 是否完整枚举 (否则简化版)
    
    Returns:
        采样计划列表
    """
    plans = []
    
    # === 基础组合: Linear × Norm 精度枚举 ===
    # 论文: 对 Stage1_OP_list 中的算子类型进行组合
    
    # 决定 Linear 是否可用 FP16
    linear_can_fp16 = True
    if config.tc_compat is not None:
        linear_can_fp16 = config.tc_compat.linear_qkvo and config.tc_compat.linear_mlp
        if not linear_can_fp16:
            logger.warning("Linear ops do not satisfy TC requirements, will stay FP32")
    
    # Linear 精度选项
    linear_options = ["fp16", "fp32"] if linear_can_fp16 else ["fp32"]
    
    # Norm 精度选项 (黑名单算子，需要测试)
    norm_options = ["fp16", "fp32"]
    
    # Plan 1: FP32 Baseline (必须)
    plans.append({
        "name": "fp32_baseline",
        "description": "全 FP32 基准 (必须运行以获取 loss_0)",
        "linear_precision": "fp32",
        "norm_precision": "fp32",
        "layer_strategy": "all",
    })
    
    # 基础组合枚举 (排除全 FP32，因为已经有了)
    for linear_prec, norm_prec in product(linear_options, norm_options):
        if linear_prec == "fp32" and norm_prec == "fp32":
            continue  # 已有 baseline
        
        plans.append({
            "name": f"linear_{linear_prec}_norm_{norm_prec}",
            "description": f"Linear {linear_prec.upper()}, Norm {norm_prec.upper()}",
            "linear_precision": linear_prec,
            "norm_precision": norm_prec,
            "layer_strategy": "all",
        })
    
    # === 按层分组策略 (论文补充) ===
    if config.enable_layer_grouping and full_enumeration:
        # 只对最激进的 Linear FP16 配置进行层分组探索
        if linear_can_fp16:
            layer_strategies = [
                ("first_half_fp16", f"Norm: 前 {num_layers//2} 层 FP16"),
                ("last_half_fp16", f"Norm: 后 {num_layers//2} 层 FP16"),
                ("alternating", "Norm: 奇数层 FP16, 偶数层 FP32"),
                ("gradual", f"Norm: 渐进式 (每 {num_layers//4} 层递减)"),
            ]
            
            for strategy, desc in layer_strategies:
                plans.append({
                    "name": f"linear_fp16_norm_{strategy}",
                    "description": f"Linear FP16, {desc}",
                    "linear_precision": "fp16",
                    "norm_precision": "mixed",
                    "layer_strategy": strategy,
                })
    
    # === 特殊探索: 混合精度 (已移除，可能导致数值不稳定) ===
    # attn_linear_fp16_mlp_fp32 和 mlp_linear_fp16_attn_fp32 
    # 这种 Attention 和 MLP 使用不同精度的配置容易导致 NaN
    # 建议使用统一的 linear_fp16_norm_* 系列配置
    
    logger.info(f"Generated {len(plans)} Stage1 sample plans")
    for i, plan in enumerate(plans):
        logger.debug(f"  {i+1}. {plan['name']}: {plan['description']}")
    
    return plans


def apply_sample_plan_to_precision_plan(
    sample_plan: Dict, 
    precision_plan,  # PrecisionPlan
    num_layers: int,
    config: Stage1Config = None
):
    """
    将采样计划应用到 PrecisionPlan
    
    Args:
        sample_plan: 采样计划 dict
        precision_plan: PrecisionPlan 实例
        num_layers: 模型层数
        config: Stage1 配置 (用于 TC 检查)
    """
    from .precision_plan import OpPrecision
    
    linear_setting = sample_plan["linear_precision"]
    norm_setting = sample_plan["norm_precision"]
    layer_strategy = sample_plan.get("layer_strategy", "all")
    
    for op in precision_plan.operators.values():
        # === Linear 算子 ===
        if op.op_type == "linear":
            if linear_setting == "fp16":
                # 检查 TC 条件
                can_use_fp16 = True
                if config and config.tc_compat:
                    can_use_fp16 = config.tc_compat.check_op(op.name)
                op.precision = OpPrecision.FP16 if can_use_fp16 else OpPrecision.FP32
            
            elif linear_setting == "fp32":
                op.precision = OpPrecision.FP32
            
            elif linear_setting == "attn_only":
                # 只有 Attention 的 Linear 用 FP16
                if any(x in op.name for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                    can_use_fp16 = True
                    if config and config.tc_compat:
                        can_use_fp16 = config.tc_compat.linear_qkvo
                    op.precision = OpPrecision.FP16 if can_use_fp16 else OpPrecision.FP32
                else:
                    op.precision = OpPrecision.FP32
            
            elif linear_setting == "mlp_only":
                # 只有 MLP 的 Linear 用 FP16
                if any(x in op.name for x in ["gate_proj", "up_proj", "down_proj"]):
                    can_use_fp16 = True
                    if config and config.tc_compat:
                        can_use_fp16 = config.tc_compat.linear_mlp
                    op.precision = OpPrecision.FP16 if can_use_fp16 else OpPrecision.FP32
                else:
                    op.precision = OpPrecision.FP32
        
        # === Norm 算子 ===
        elif op.op_type == "norm":
            if norm_setting == "fp16":
                op.precision = OpPrecision.FP16
            
            elif norm_setting == "fp32":
                op.precision = OpPrecision.FP32
            
            elif norm_setting == "mixed":
                # 按层策略决定
                layer_idx = op.layer_idx
                
                if layer_strategy == "first_half_fp16":
                    if 0 <= layer_idx < num_layers // 2:
                        op.precision = OpPrecision.FP16
                    else:
                        op.precision = OpPrecision.FP32
                
                elif layer_strategy == "last_half_fp16":
                    if layer_idx >= num_layers // 2:
                        op.precision = OpPrecision.FP16
                    else:
                        op.precision = OpPrecision.FP32
                
                elif layer_strategy == "alternating":
                    # 奇数层 FP16, 偶数层 FP32
                    if layer_idx >= 0 and layer_idx % 2 == 1:
                        op.precision = OpPrecision.FP16
                    else:
                        op.precision = OpPrecision.FP32
                
                elif layer_strategy == "gradual":
                    # 渐进式: 前 1/4 FP16, 中间 1/2 FP32, 后 1/4 看情况
                    quarter = num_layers // 4
                    if 0 <= layer_idx < quarter:
                        op.precision = OpPrecision.FP16
                    else:
                        op.precision = OpPrecision.FP32
                
                else:
                    # 默认 FP32
                    op.precision = OpPrecision.FP32
