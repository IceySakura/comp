"""
CoMP: Convergence-aware operator-wise Mixed-Precision training

论文复现框架

核心组件:
1. PrecisionPlan: 算子级精度配置管理
2. Stage1Config: Stage1 采样配置 (含 TC 检查)
3. Stage1Sampler: Epoch-based 收敛感知采样
4. Stage2Sampler: Batch-based 性能优化采样
5. LlamaForCausalLM: 支持动态精度的 LLaMA 模型

使用流程:
    1. 配置 Stage1Config (包括 TC 兼容性检查)
    2. 运行 Stage1Sampler 确保收敛
    3. 运行 Stage2Sampler 优化性能
    4. 使用最终计划进行 Post-training
"""

from .precision_plan import (
    PrecisionPlan,
    OpPrecision,
    OperatorInfo,
    create_plan_from_model,
)

from .stage1_config import (
    Stage1Config,
    TCCompatibility,
    LLAMA_STAGE1_CONFIG,
    create_llama_stage1_config,
    get_stage1_op_config,
    get_default_precision_for_op,
    generate_stage1_sample_plans,
    apply_sample_plan_to_precision_plan,
)

from .stage1_sampler import (
    Stage1Sampler,
    SampleResult,
    Stage1Result,
)

from .stage2_sampler import (
    Stage2Sampler,
    Stage2SampleResult,
    Stage2Result,
    OperatorSegment,
)

from .modeling_llama_comp import (
    CoMPLlamaForCausalLM as LlamaForCausalLM,
    CoMPLlamaModel as LlamaModel,
    CoMPLlamaDecoderLayer as LlamaDecoderLayer,
    CoMPLlamaAttention as LlamaAttention,
    CoMPLlamaMLP as LlamaMLP,
    CoMPLinear,
    CoMPRMSNorm,
)

__all__ = [
    # Precision Plan
    "PrecisionPlan",
    "OpPrecision", 
    "OperatorInfo",
    "create_plan_from_model",
    
    # Stage1 Config
    "Stage1Config",
    "TCCompatibility",
    "LLAMA_STAGE1_CONFIG",
    "create_llama_stage1_config",
    "get_stage1_op_config",
    "get_default_precision_for_op",
    "generate_stage1_sample_plans",
    "apply_sample_plan_to_precision_plan",
    
    # Stage1 Sampler
    "Stage1Sampler",
    "SampleResult",
    "Stage1Result",
    
    # Stage2 Sampler
    "Stage2Sampler",
    "Stage2SampleResult",
    "Stage2Result",
    "OperatorSegment",
    
    # Model
    "LlamaForCausalLM",
    "LlamaModel",
    "LlamaDecoderLayer",
    "LlamaAttention",
    "LlamaMLP",
    "CoMPLinear",
    "CoMPRMSNorm",
]

__version__ = "0.2.0"
