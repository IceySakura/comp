"""
激活值量化模块 - comp_quant

论文设置 (Table 2 - activation quantization):
- High (高精度): 8-bit 量化
- Low (低精度): 4-bit 量化
- 量化方式: token-wise quantization (per-token)

CoMP vs GNMR:
- GNMR: 运行时动态选择精度（基于 α_t, β_t 阈值）
- CoMP: 预设实验确定精度，训练中固定

数据流:
- Embedding/lm_head: FP32 参数
- 中间层: BF16 数据流
- 线性层输出: 按需量化到 8-bit 或 4-bit
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List


# ============== 精度常量定义 ==============
# 按照论文 4-bit/8-bit 设置
PRECISION_HIGH = "int8"    # 高精度: 8-bit 量化
PRECISION_LOW = "int4"     # 低精度: 4-bit 量化
PRECISION_NONE = "none"    # 不量化（BF16 直通）

# 兼容旧接口
PRECISION_BF16 = "none"
PRECISION_FP32 = "none"
PRECISION_INT8 = "int8"
PRECISION_INT6 = "int6"
PRECISION_INT4 = "int4"

# 量化位宽映射
QUANT_BITS_MAP = {
    "none": 16,   # 不量化
    "bf16": 16,
    "fp32": 32,
    "fp16": 16,
    "int8": 8,
    "int6": 6,
    "int4": 4,
}


# ============== STE 量化核心 ==============
class QuantSTE(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) 量化操作
    
    前向传播: 对称量化 -> 反量化（模拟精度损失）
    反向传播: 直接传递梯度（跳过量化的不可导部分）
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, bits: int):
        # 量化范围 (对称量化)
        q_min = -2 ** (bits - 1)
        q_max = 2 ** (bits - 1) - 1
        
        # 量化 -> 反量化
        # 确保 scale 不为 0
        safe_scale = scale.clamp(min=1e-8)
        scaled_x = x / safe_scale
        q_data = torch.clamp(scaled_x, q_min, q_max).round()
        return q_data * safe_scale  # 返回反量化后的值
    
    @staticmethod
    def backward(ctx, grad_output):
        # STE: 直接传递梯度
        # 检查梯度是否有 NaN
        if torch.isnan(grad_output).any():
            print("[WARN] QuantSTE backward: grad has NaN!")
            return torch.zeros_like(grad_output), None, None
        return grad_output.clone(), None, None


# ============== 量化函数 ==============
def quantize_activation(x: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Per-tensor 对称量化（保持 dtype 不变）
    
    Args:
        x: 输入张量
        bits: 量化位宽 (4/6/8)
    
    Returns:
        量化-反量化后的张量
    """
    if bits >= 16:
        return x  # 不量化
    
    input_dtype = x.dtype
    x_cont = x.contiguous()
    
    # 计算 scale（per-tensor）
    with torch.no_grad():
        max_val = x_cont.abs().amax()
        scale = (max_val + 1e-12) / (2 ** (bits - 1) - 1)
        scale = scale.to(x.device)
    
    # STE 量化
    out = QuantSTE.apply(x_cont.float(), scale.float(), bits)
    
    return out.to(input_dtype)


def quantize_activation_per_token(x: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Per-token 量化激活值（论文使用的方式）
    
    论文引用: "token-wise quantization for the activations of each linear operator"
    
    Args:
        x: 输入张量 [batch, seq_len, hidden_dim]
        bits: 量化位宽 (4/6/8)
    
    Returns:
        量化-反量化后的张量
    """
    if bits >= 16:
        return x
    
    # 【调试】检查输入是否有 NaN/Inf
    if torch.isnan(x).any() or torch.isinf(x).any():
        print(f"[WARN] quantize_activation_per_token: input has NaN/Inf!")
        return x  # 跳过量化，返回原值
    
    input_dtype = x.dtype
    x_cont = x.contiguous()
    
    # per-token: 每个 token 独立计算 scale
    with torch.no_grad():
        # [batch, seq_len, 1]
        max_vals = x_cont.abs().amax(dim=-1, keepdim=True)
        # 防止 scale 为 0 导致除法问题
        scale = (max_vals.clamp(min=1e-8)) / (2 ** (bits - 1) - 1)
        scale = scale.to(x.device)
    
    # STE 量化
    out = QuantSTE.apply(x_cont.float(), scale.float(), bits)
    
    # 【调试】检查输出是否有 NaN/Inf
    if torch.isnan(out).any() or torch.isinf(out).any():
        print(f"[WARN] quantize_activation_per_token: output has NaN/Inf after quant!")
        return x.clone()  # 量化出问题，返回原值
    
    return out.to(input_dtype)


# ============== 工具函数 ==============
def get_quant_bits(precision: str) -> int:
    """获取精度对应的量化位宽"""
    return QUANT_BITS_MAP.get(precision, 16)


def is_low_precision(precision: str) -> bool:
    """判断是否需要量化"""
    return precision in [PRECISION_INT8, PRECISION_INT6, PRECISION_INT4]


def is_high_precision(precision: str) -> bool:
    """判断是否为高精度 (8-bit)"""
    return precision == PRECISION_HIGH


def is_4bit(precision: str) -> bool:
    """判断是否为 4-bit 低精度"""
    return precision == PRECISION_LOW


# ============== CoMP 精度管理 ==============
class CompPrecisionManager:
    """
    CoMP 精度管理器
    
    功能:
    1. Profiling 阶段收集算子敏感度
    2. 根据敏感度排名生成精度分配计划
    3. 训练阶段按计划固定执行
    
    与 GNMR 的区别:
    - GNMR: 每步动态判断
    - CoMP: 预设确定，训练中不变
    """
    
    def __init__(self, high_precision: str = PRECISION_HIGH, 
                 low_precision: str = PRECISION_LOW):
        """
        Args:
            high_precision: 高精度配置 (默认 8-bit)
            low_precision: 低精度配置 (默认 4-bit)
        """
        self.high_precision = high_precision
        self.low_precision = low_precision
        
        # 算子敏感度记录 (profiling 阶段填充)
        self.op_sensitivity: Dict[str, float] = {}
        
        # 精度分配计划 (profiling 后生成)
        self.precision_plan: Dict[str, str] = {}
        
        # 状态
        self.is_profiling = False
        self.plan_generated = False
    
    def start_profiling(self):
        """开始 profiling 阶段"""
        self.is_profiling = True
        self.op_sensitivity.clear()
        print("[CoMP] Profiling started...")
    
    def record_sensitivity(self, op_name: str, grad_norm: float):
        """记录算子的梯度范数（敏感度指标）"""
        if not self.is_profiling:
            return
        
        if op_name not in self.op_sensitivity:
            self.op_sensitivity[op_name] = []
        
        # 记录历史梯度范数（用于后续分析）
        if isinstance(self.op_sensitivity[op_name], list):
            self.op_sensitivity[op_name].append(grad_norm)
    
    def end_profiling(self, high_ratio: float = 0.25):
        """
        结束 profiling，生成精度分配计划
        
        Args:
            high_ratio: 高精度算子比例 (论文中 maxO=6, 即 25%)
        """
        self.is_profiling = False
        
        # 计算每个算子的平均敏感度
        avg_sensitivity = {}
        for op_name, values in self.op_sensitivity.items():
            if isinstance(values, list) and len(values) > 0:
                # 使用方差作为敏感度指标（方差大 = 不稳定 = 敏感）
                avg_sensitivity[op_name] = torch.tensor(values).var().item()
            else:
                avg_sensitivity[op_name] = 0.0
        
        # 按敏感度排序
        sorted_ops = sorted(avg_sensitivity.items(), key=lambda x: x[1], reverse=True)
        
        # Top-K 敏感算子用高精度
        num_high = int(len(sorted_ops) * high_ratio)
        
        self.precision_plan.clear()
        for i, (op_name, sensitivity) in enumerate(sorted_ops):
            if i < num_high:
                self.precision_plan[op_name] = self.high_precision
            else:
                self.precision_plan[op_name] = self.low_precision
        
        self.plan_generated = True
        print(f"[CoMP] Precision plan generated: {num_high} high-precision ops, "
              f"{len(sorted_ops) - num_high} low-precision ops")
    
    def get_precision(self, op_name: str) -> str:
        """获取算子的精度配置"""
        if not self.plan_generated:
            # 还没生成计划时，默认用高精度
            return self.high_precision
        return self.precision_plan.get(op_name, self.low_precision)
    
    def set_all_high(self):
        """所有算子设为高精度 (baseline)"""
        for op_name in self.precision_plan:
            self.precision_plan[op_name] = self.high_precision
    
    def set_all_low(self):
        """所有算子设为低精度 (baseline)"""
        for op_name in self.precision_plan:
            self.precision_plan[op_name] = self.low_precision
    
    def get_stats(self) -> Dict:
        """获取精度分配统计"""
        if not self.plan_generated:
            return {"status": "not_generated"}
        
        high_count = sum(1 for p in self.precision_plan.values() if p == self.high_precision)
        low_count = len(self.precision_plan) - high_count
        
        return {
            "total_ops": len(self.precision_plan),
            "high_precision_ops": high_count,
            "low_precision_ops": low_count,
            "high_ratio": high_count / len(self.precision_plan) if self.precision_plan else 0,
        }


# 全局精度管理器实例
_precision_manager: Optional[CompPrecisionManager] = None


def get_precision_manager() -> CompPrecisionManager:
    """获取全局精度管理器"""
    global _precision_manager
    if _precision_manager is None:
        _precision_manager = CompPrecisionManager()
    return _precision_manager


def set_precision_manager(manager: CompPrecisionManager):
    """设置全局精度管理器"""
    global _precision_manager
    _precision_manager = manager
