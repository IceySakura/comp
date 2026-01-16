"""
comp_quant: 4-bit/8-bit 激活值量化的 CoMP 实现

论文设置 (Table 2 - activation quantization):
- High (高精度): 8-bit 量化
- Low (低精度): 4-bit 量化
- 量化方式: token-wise quantization (per-token)

CoMP vs GNMR:
- GNMR: 运行时动态选择精度（基于 α_t, β_t 阈值）
- CoMP: 预设实验确定精度，训练中固定

Baseline 模式:
- all_8bit: 全 8-bit (静态高精度)
- all_4bit: 全 4-bit (静态低精度)
- all_none: 全 BF16 不量化 (精度上界)
- comp: CoMP 预分配模式

用法示例:
    from comp_quant import QuantLlamaForCausalLM, PRECISION_HIGH, PRECISION_LOW
    
    model = QuantLlamaForCausalLM(config)
    
    # Baseline: 全 8-bit
    model.set_mode("all_8bit")
    
    # Baseline: 全 4-bit
    model.set_mode("all_4bit")
    
    # CoMP: 预分配模式
    model.apply_comp_plan(high_ratio=0.25)  # 25% 高精度
"""

from .activation_quant import (
    QuantSTE,
    quantize_activation,
    quantize_activation_per_token,
    get_quant_bits,
    is_low_precision,
    PRECISION_HIGH,
    PRECISION_LOW,
    PRECISION_NONE,
    PRECISION_INT8,
    PRECISION_INT6,
    PRECISION_INT4,
    CompPrecisionManager,
    get_precision_manager,
    set_precision_manager,
)
from .modeling_llama_quant import (
    QuantLinear,
    QuantRMSNorm,
    QuantLlamaForCausalLM,
    QuantLlamaModel,
    QuantLlamaDecoderLayer,
)

__all__ = [
    # 量化核心
    "QuantSTE",
    "quantize_activation",
    "quantize_activation_per_token",
    "get_quant_bits",
    "is_low_precision",
    # 精度常量
    "PRECISION_HIGH",
    "PRECISION_LOW", 
    "PRECISION_NONE",
    "PRECISION_INT8",
    "PRECISION_INT6",
    "PRECISION_INT4",
    # 精度管理
    "CompPrecisionManager",
    "get_precision_manager",
    "set_precision_manager",
    # 模型组件
    "QuantLinear",
    "QuantRMSNorm",
    "QuantLlamaForCausalLM",
    "QuantLlamaModel",
    "QuantLlamaDecoderLayer",
]
