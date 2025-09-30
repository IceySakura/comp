from enum import Enum
import torch

# 为支持FP8，增加 torch.float8_e4m3fn 类型
# 如果您的PyTorch版本较旧，可能需要更新
try:
    _fp8_e4m3fn_dtype = torch.float8_e4m3fn
except AttributeError:
    # 在不支持的环境中提供一个备用值，以防脚本出错
    _fp8_e4m3fn_dtype = torch.bfloat16 
    print("警告: 当前PyTorch版本不支持FP8，已用BF16作为备用。")


class PrecisionType(Enum):
    FP32 = torch.float32
    FP16 = torch.float16
    BF16 = torch.bfloat16
    # 根据报告，增加E4M3格式的FP8
    FP8_E4M3 = _fp8_e4m3fn_dtype

# DeepSeek V3 精度配置：根据技术报告更新
DEEPSEEK_V3_PRECISION_CONFIG = {
    # 1. 静态高精度模块: 固定精度，不参与GSS调整
    #    模块名关键字 -> 精度类型
    "static_modules": {
        "embed_tokens": PrecisionType.FP32, # Llama中的Embedding层
        "norm": PrecisionType.FP32,         # Llama中的Normalization层
        "lm_head": PrecisionType.FP32,      # Llama中的输出头
        "self_attn": PrecisionType.BF16,    # Llama中的Attention模块
    },
    "gss_policy": {
        "base_precision": PrecisionType.FP8_E4M3,      # 默认低精度
        "fallback_precision": PrecisionType.BF16,    # GSS超阈值时切换到的高精度
    }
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