from enum import Enum
import torch

class PrecisionType(Enum):
    FP32 = torch.float32
    FP16 = torch.float16
    BF16 = torch.bfloat16

# DeepSeek V3 精度配置：高精度固定，低精度可按层配置
DEEPSEEK_V3_PRECISION_CONFIG = {
    # 固定FP32的模块
    "fp32_modules": {
        "norm": PrecisionType.FP32,
        "embedding": PrecisionType.FP32,
        "lm_head": PrecisionType.FP32
    },
    # 高精度模块固定类型（所有层统一）
    "fixed_high_precision": PrecisionType.FP32,
    # 低精度模块默认类型
    # 【重要修复】FP16 动态范围有限（max ~65504），从头训练时容易溢出导致 NaN
    # 改为 FP32 以确保数值稳定性（或者可以考虑 BF16 作为折中方案）
    "default_low_precision": PrecisionType.FP32  # 原来是 FP16，改为 FP32
}

def cast_tensor(tensor: torch.Tensor, dtype: PrecisionType) -> torch.Tensor:
    """根据精度类型转换张量"""
    if tensor.dtype != dtype.value:
        return tensor.to(dtype.value)
    return tensor

def get_layer_low_precision(layer_idx: int, low_precision_layers: dict = None) -> PrecisionType:
    """获取指定层的低精度类型，支持按层配置"""
    if low_precision_layers and layer_idx in low_precision_layers:
        return low_precision_layers[layer_idx]
    return DEEPSEEK_V3_PRECISION_CONFIG["default_low_precision"]