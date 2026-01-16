"""
CoMP: Convergence-aware operator-wise Mixed-Precision training

精度计划管理模块
- PrecisionPlan: 管理算子级精度配置
- 支持序列化/反序列化为字符串表示
"""

from enum import Enum
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import json


class OpPrecision(Enum):
    """算子精度类型"""
    FP16 = "fp16"
    FP32 = "fp32"
    BF16 = "bf16"
    
    def to_bit(self) -> str:
        """转换为 CoMP 论文中的 bit 表示: 0=FP16, 1=FP32"""
        return "0" if self == OpPrecision.FP16 else "1"
    
    @classmethod
    def from_bit(cls, bit: str) -> "OpPrecision":
        """从 bit 表示恢复"""
        return cls.FP16 if bit == "0" else cls.FP32


@dataclass
class OperatorInfo:
    """算子信息"""
    name: str              # 算子全名，如 "model.layers.0.self_attn.q_proj"
    op_type: str           # 算子类型，如 "linear", "norm"
    layer_idx: int         # 所在层索引
    precision: OpPrecision = OpPrecision.FP32  # 当前精度
    in_stage1_list: bool = False  # 是否在 Stage1 OP List 中
    
    def __hash__(self):
        return hash(self.name)


@dataclass  
class PrecisionPlan:
    """
    精度计划：管理整个模型的算子级精度配置
    
    核心功能:
    1. 存储所有算子的精度设置
    2. 序列化/反序列化为字符串 (论文中的 "01..." 表示)
    3. 支持按层/按类型批量设置精度
    """
    operators: Dict[str, OperatorInfo] = field(default_factory=dict)
    
    # 元信息
    num_layers: int = 0
    plan_string: str = ""  # 缓存的字符串表示
    
    def add_operator(self, op_info: OperatorInfo):
        """添加算子"""
        self.operators[op_info.name] = op_info
        self._invalidate_cache()
    
    def set_precision(self, op_name: str, precision: OpPrecision):
        """设置单个算子精度"""
        if op_name in self.operators:
            self.operators[op_name].precision = precision
            self._invalidate_cache()
    
    def set_layer_precision(self, layer_idx: int, precision: OpPrecision):
        """设置整层精度"""
        for op in self.operators.values():
            if op.layer_idx == layer_idx:
                op.precision = precision
        self._invalidate_cache()
    
    def set_type_precision(self, op_type: str, precision: OpPrecision):
        """按算子类型设置精度"""
        for op in self.operators.values():
            if op.op_type == op_type:
                op.precision = precision
        self._invalidate_cache()
    
    def set_all_precision(self, precision: OpPrecision):
        """设置所有算子为同一精度"""
        for op in self.operators.values():
            op.precision = precision
        self._invalidate_cache()
    
    def get_stage1_operators(self) -> List[OperatorInfo]:
        """获取 Stage1 OP List 中的算子"""
        return [op for op in self.operators.values() if op.in_stage1_list]
    
    def get_non_stage1_operators(self) -> List[OperatorInfo]:
        """获取不在 Stage1 OP List 中的算子"""
        return [op for op in self.operators.values() if not op.in_stage1_list]
    
    def to_string(self) -> str:
        """
        序列化为字符串表示
        按算子名称排序，0=FP16, 1=FP32
        """
        if self.plan_string:
            return self.plan_string
        
        sorted_ops = sorted(self.operators.values(), key=lambda x: x.name)
        self.plan_string = "".join(op.precision.to_bit() for op in sorted_ops)
        return self.plan_string
    
    def from_string(self, plan_str: str):
        """从字符串恢复精度设置"""
        sorted_ops = sorted(self.operators.values(), key=lambda x: x.name)
        
        if len(plan_str) != len(sorted_ops):
            raise ValueError(f"Plan string length {len(plan_str)} != operators count {len(sorted_ops)}")
        
        for op, bit in zip(sorted_ops, plan_str):
            op.precision = OpPrecision.from_bit(bit)
        
        self._invalidate_cache()
    
    def _invalidate_cache(self):
        """清除缓存"""
        self.plan_string = ""
    
    def clone(self) -> "PrecisionPlan":
        """深拷贝"""
        new_plan = PrecisionPlan(num_layers=self.num_layers)
        for name, op in self.operators.items():
            new_plan.operators[name] = OperatorInfo(
                name=op.name,
                op_type=op.op_type,
                layer_idx=op.layer_idx,
                precision=op.precision,
                in_stage1_list=op.in_stage1_list
            )
        return new_plan
    
    def count_fp16(self) -> int:
        """统计 FP16 算子数量"""
        return sum(1 for op in self.operators.values() if op.precision == OpPrecision.FP16)
    
    def count_fp32(self) -> int:
        """统计 FP32 算子数量"""
        return sum(1 for op in self.operators.values() if op.precision == OpPrecision.FP32)
    
    def summary(self) -> str:
        """返回精度配置摘要"""
        fp16_count = self.count_fp16()
        fp32_count = self.count_fp32()
        total = len(self.operators)
        return f"PrecisionPlan: {fp16_count}/{total} FP16, {fp32_count}/{total} FP32"
    
    def to_dict(self) -> Dict:
        """导出为字典"""
        return {
            "num_layers": self.num_layers,
            "plan_string": self.to_string(),
            "operators": {
                name: {
                    "op_type": op.op_type,
                    "layer_idx": op.layer_idx,
                    "precision": op.precision.value,
                    "in_stage1_list": op.in_stage1_list
                }
                for name, op in self.operators.items()
            }
        }
    
    def save(self, path: str):
        """保存到文件"""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "PrecisionPlan":
        """从文件加载"""
        with open(path, "r") as f:
            data = json.load(f)
        
        plan = cls(num_layers=data["num_layers"])
        for name, op_data in data["operators"].items():
            plan.operators[name] = OperatorInfo(
                name=name,
                op_type=op_data["op_type"],
                layer_idx=op_data["layer_idx"],
                precision=OpPrecision(op_data["precision"]),
                in_stage1_list=op_data["in_stage1_list"]
            )
        return plan


def create_plan_from_model(model, stage1_op_config: Dict) -> PrecisionPlan:
    """
    从模型结构创建精度计划
    
    Args:
        model: LLaMA 模型
        stage1_op_config: Stage1 OP List 配置
            {
                "linear": ["q_proj", "k_proj", ...],
                "norm": ["input_layernorm", ...],
            }
    
    Returns:
        PrecisionPlan 实例
    """
    plan = PrecisionPlan()
    
    # 获取层数
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        num_layers = len(model.model.layers)
    elif hasattr(model, 'layers'):
        num_layers = len(model.layers)
    else:
        raise ValueError("Cannot determine number of layers from model")
    
    plan.num_layers = num_layers
    
    # 遍历模型参数，识别算子
    for name, module in model.named_modules():
        # 解析层索引
        layer_idx = -1
        if ".layers." in name:
            parts = name.split(".")
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts) and parts[i+1].isdigit():
                    layer_idx = int(parts[i+1])
                    break
        
        # 识别算子类型
        op_type = None
        in_stage1 = False
        
        # 检查是否是 Linear 层
        if hasattr(module, 'weight') and len(list(module.parameters())) > 0:
            module_class = module.__class__.__name__
            
            if "Linear" in module_class:
                op_type = "linear"
                # 检查是否在 Stage1 list
                for key in stage1_op_config.get("linear", []):
                    if key in name:
                        in_stage1 = True
                        break
            
            elif "Norm" in module_class or "RMSNorm" in module_class:
                op_type = "norm"
                for key in stage1_op_config.get("norm", []):
                    if key in name:
                        in_stage1 = True
                        break
        
        if op_type:
            op_info = OperatorInfo(
                name=name,
                op_type=op_type,
                layer_idx=layer_idx,
                precision=OpPrecision.FP32,  # 默认 FP32
                in_stage1_list=in_stage1
            )
            plan.add_operator(op_info)
    
    return plan
