import os
import time
import json
import random
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

from typing import Optional

import torch
import torch.nn as nn
import torch.utils.data
import torch.distributed as dist

import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import LlamaForCausalLM as HF_LlamaForCausalLM

import datasets
import datasets.distributed

from tqdm import tqdm
from loguru import logger

from peft_pretraining import training_utils, args_utils
from peft_pretraining.dataloader import PreprocessedIterableDataset
from peft_pretraining.modeling_llama import LlamaForCausalLM

import bitsandbytes as bnb
from galore_torch import GaLoreAdamW, GaLoreAdamW8bit, GaLoreAdafactor

transformers.logging.set_verbosity_error()

def parse_args(args):
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--use_hf_model", default=False, action="store_true")
    parser.add_argument("--continue_from", type=str, default=None)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--optimizer", default="Adam")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["linear", "cosine", "cosine_restarts"])
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument("--num_training_steps", type=int, default=10_000,
                        help="Number of **update steps** to train for. "
                             "Notice that gradient accumulation is taken into account.")
    parser.add_argument("--max_train_tokens", type=training_utils.max_train_tokens_to_number, default=None,
                        help="Number of tokens to train on. Overwrites num_training_steps. "
                             "You can use M and B suffixes, e.g. 100M or 1B.")
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--tags", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_bf16_supported() else "float32")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--grad_clipping", type=float, default=0.0)   
    # quant bits
    parser.add_argument("--dynamic_quant", default=False)
    parser.add_argument("--quant_bits", type=int, default=8)
    parser.add_argument("--bits_high", type=int, default=8)
    parser.add_argument("--bits_low", type=int, default=4)
    # beta1 for adafactor
    parser.add_argument("--beta1", type=float, default=0.0)
    
    # GaLore parameters
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--update_proj_gap", type=int, default=50)
    parser.add_argument("--galore_scale", type=float, default=1.0)
    parser.add_argument("--proj_type", type=str, default="std")
    
    # disable ddp, single_gpu
    parser.add_argument("--single_gpu", default=False, action="store_true")
    
    args = parser.parse_args(args)

    args = args_utils.check_args_torchrun_main(args)
    return args

class QuantSTE(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) 量化操作
    前向传播: 模拟对称量化+反量化过程
    反向传播: 直接将梯度传递给输入 (忽略量化操作的导数不连续性)
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, bits: int):
        ctx.save_for_backward(scale)
        ctx.bits = bits  # 保存静态参数

        # 量化范围计算（保持与原张量设备一致）
        q_min = -2 ** (bits - 1)
        q_max = 2 ** (bits - 1) - 1

        # 量化操作（保留计算图连接）
        scaled_x = x / (scale + 1e-8)  # 防止除零
        q_data = torch.clamp(scaled_x, q_min, q_max).round()
        return q_data * scale  # 反量化后的值

    @staticmethod
    def backward(ctx, grad_output):
        scale, = ctx.saved_tensors
        # 直接传递梯度（跳过量化操作的不可导部分）
        return grad_output.clone(), None, None  # scale和bits不参与梯度计算

class ActivationQuantizer:
    """
    动态激活值量化工具（支持梯度补偿）
    功能:
    - 自动为指定层注册量化前向Hook
    - 使用STE机制保持梯度流动
    - 支持嵌套输出结构（如Transformer的多头注意力输出）
    """
    def __init__(self, bits: int = 8, quant_layers: Optional[list] = None):
        self.bits = bits
        self.quant_buffers = {}
        self.active = True
        self.hooks = []
        self.quant_layers = quant_layers or ['mlp', 'attn']

    def _quantize(self, x: torch.Tensor, layer_id: str) -> torch.Tensor:
        """修复内存连续性问题的量化方法"""
        if not self.active or x is None:
            return x

        # 确保张量连续性（关键修复）
        x_contiguous = x.contiguous()
        original_shape = x_contiguous.shape

        # 动态计算量化参数
        with torch.no_grad():
            # 维度自适应处理
            if x_contiguous.ndim >= 2:
                # 使用reshape保证内存连续性 (不要用view)
                flattened = x_contiguous.reshape(-1, x_contiguous.shape[-1])
            else:
                flattened = x_contiguous.unsqueeze(-1)

            max_vals = flattened.abs().amax(dim=-1, keepdim=True)
            max_vals = max_vals.reshape(*original_shape[:-1], 1)  # 保持原始维度结构
            scale = (max_vals + 1e-12) / (2 ** (self.bits-1) - 1)
            scale = scale.to(x.device)

        self.quant_buffers[layer_id] = {
            'scale': scale.detach().clone(),
            'original_shape': original_shape
        }

        return QuantSTE.apply(x_contiguous, scale, self.bits)

    def _recursive_quant(self, data, layer_id: str):
        """改进的递归量化方法"""
        if isinstance(data, torch.Tensor):
            return self._quantize(data, layer_id)
        elif isinstance(data, (tuple, list)):
            # 生成器表达式代替直接构造，避免类型转换问题
            return type(data)(
                self._recursive_quant(elem, f"{layer_id}_sub{idx}") 
                for idx, elem in enumerate(data)
            )
        elif isinstance(data, dict):
            # 兼容字典类型输出
            return {
                k: self._recursive_quant(v, f"{layer_id}_{k}") 
                for k, v in data.items()
            }
        else:
            # 跳过不可量化类型
            return data

    def _forward_hook(self, module: nn.Module, inputs, outputs, layer_id: str):
        """修复后的前向hook"""
        try:
            return self._recursive_quant(outputs, layer_id)
        except Exception as e:
            print(f"量化过程中出现异常 (层 {layer_id}): {str(e)}")
            return outputs  # 失败时返回原始输出

    def register_hooks(self, model: nn.Module):
        """更健壮的hook注册方法"""
        for name, module in model.named_modules():
            if any(key in name for key in self.quant_layers):
                # 使用偏函数正确绑定layer_id
                hook = module.register_forward_hook(
                    lambda m, inp, out, lid=name: self._forward_hook(m, inp, out, lid)
                )
                self.hooks.append(hook)

    def remove_hooks(self):
        """移除所有注册的Hook"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def enable(self):
        """启用量化"""
        self.active = True

    def disable(self):
        """禁用量化（直通模式）"""
        self.active = False

    def __del__(self):
        self.remove_hooks()


'''
class ActivationQuantizer:
    def __init__(self, bits=8):
        self.bits = bits
        self.quant_buffers = {}  # 存储量化参数的字典
        self.active = True
        self.hooks = []
    
    def _quantize(self, x: torch.Tensor, layer_id: str) -> torch.Tensor:
        """逐token动态量化实现"""
        if not self.active:
            return x
        
        # 分离梯度计算（关键步骤）
        with torch.no_grad():
            x_fp32 = x.float()  # 转FP32计算确保精度
            print(x_fp32.shape)
            batch, seq_len, hidden = x_fp32.shape
            
            # 逐token量化（沿序列维度）
            max_vals = x_fp32.abs().amax(dim=-1, keepdim=True)  # [B, S, 1]
            scales = (max_vals + 1e-12) / (2 ** (self.bits-1) - 1)
            
            # 量化到int8
            q_data = (x_fp32 / scales).round().clamp(-128, 127).to(torch.int8)
            
            # 存储量化参数
            self.quant_buffers[layer_id] = {
                'scale': scales.to(x.dtype),  # 存为原始精度类型（BF16）
                'shape': x.shape
            }
            
            # 重建BF16格式的张量（用于后续计算）
            return (q_data.float() * scales).to(x.dtype)
    
    def register_hooks(self, model: nn.Module):
        """为所有FFN和Attention层注册钩子"""
        for name, layer in model.named_modules():
            if 'mlp' in name or 'attn' in name:  # 根据实际模块名调整
                layer.register_forward_hook(
                    self._forward_hook(name)
                )
                layer.register_full_backward_hook(
                    self._backward_hook(name)
                )
    
    def _forward_hook(self, layer_id: str):
        def hook(module, inputs, outputs):
            if isinstance(outputs, tuple):
                # 处理多返回值情况（如Attention层的KV缓存）
                quant_outputs = tuple(
                    self._quantize(out, f"{layer_id}_part{i}") 
                    for i, out in enumerate(outputs)
                )
                return quant_outputs
            else:
                return self._quantize(outputs, layer_id)
            return self._quantize(outputs, layer_id)
        return hook
    
    def _backward_hook(self, layer_id: str):
        def hook(module, grad_inputs, grad_outputs):
            if not self.active:
                return grad_inputs
            
            # 从缓存获取量化参数
            buffer_key = layer_id
            if buffer_key not in self.quant_buffers:
                return grad_inputs
            
            scale = self.quant_buffers[buffer_key]['scale']
            original_shape = self.quant_buffers[buffer_key]['shape']
            
            # 梯度修正（STE处理）
            adjusted_grads = []
            for g_in in grad_inputs:
                if g_in is None:
                    adjusted_grads.append(None)
                    continue
                
                # 梯度缩放补偿
                grad_scaled = g_in * scale.expand_as(g_in)
                adjusted_grads.append(grad_scaled)
            
            return tuple(adjusted_grads)
        return hook

    def clear_buffers(self):
        self.quant_buffers.clear()
'''
# GSS监控类（独立功能）
class GSSMonitor:
    def __init__(self, model, log_dir="gss_logs", target_layers=None):
        self.history = defaultdict(lambda: {'total': 0.0, 'count': 0})
        self.full_history = defaultdict(list)  # 新增：完整历史记录
        self.target_layers = target_layers or ["mlp", "attn"]  # 目标层类型
        self.hooks = []
        self.log_dir = log_dir
        self.step = 1

        # # 打印所有参数名用于调试
        # print("Parameter Name Samples:")
        # for name, _ in list(model.named_parameters())[:5]:
        #     print(f" - {name}")

        # 注册钩子
        monitored_modules = set()
        for name, param in model.named_parameters():
            if param.requires_grad and any(
                layer in name for layer in self.target_layers  # 宽松匹配
            ):
                # 改进的路径解析
                module_path = name                
                monitored_modules.add(module_path)
                hook = param.register_hook(
                    lambda grad, mp=module_path: self._record_grad(grad, mp)
                )
                self.hooks.append(hook)

        # print(f"\n实际监控的模块 ({len(monitored_modules)} 个):")
        # for mod in sorted(monitored_modules):
        #     print(f" - {mod}")
        
        # 初始化日志目录
        os.makedirs(log_dir, exist_ok=True)
        self.csv_path = os.path.join(log_dir, "gss_log.csv")
        with open(self.csv_path, 'w') as f:
            f.write("step,module,gss\n")
    
    def _record_grad(self, grad, param_name):
        """梯度记录逻辑保持不变"""
        module_path = param_name
        grad_norm = torch.norm(grad, p=2).item()
        
        self.history[module_path]['total'] += grad_norm
        self.history[module_path]['count'] += 1
        self.history[module_path]['current'] = grad_norm
    
    def calculate_gss(self):
        """GSS计算逻辑保持不变"""
        gss_values = {}
        for module, stats in self.history.items():
            if self.step > 1:
                avg = (stats['total'] - stats['current']) / self.step
                gss = stats['current'] / (avg+1e-12)
            else:
                gss = 1.0
            gss_values[module] = gss
        return gss_values
    
    def log_step(self):
        """新增：记录完整历史"""
        gss_data = self.calculate_gss()
        
        # 更新全量历史记录
        for module, gss in gss_data.items():
            self.full_history[module].append(gss)
        
        # 写入实时CSV（保持不变）
        with open(self.csv_path, 'a') as f:
            for module, gss in gss_data.items():
                f.write(f"{self.step},{module},{gss:.6f}\n")
        
        self.step += 1
        return gss_data
    
    def export_history(self, fmt="parquet", filename=None):
        """
        新增数据导出方法
        :param fmt: 导出格式，支持 csv/parquet/json
        :param filename: 自定义文件名（可选）
        """
        # 构建数据列表
        data = []
        for module, gss_list in self.full_history.items():
            for step, gss in enumerate(gss_list):
                data.append({
                    "module": module,
                    "step": step,
                    "gss": gss
                })
        
        # 转换为DataFrame
        df = pd.DataFrame(data)
        
        # 确定输出路径
        if not filename:
            filename = f"full_gss_history.{fmt}"
        output_path = os.path.join(self.log_dir, filename)
        
        # 根据格式保存
        if fmt == "csv":
            df.to_csv(output_path, index=False)
        elif fmt == "parquet":
            df.to_parquet(output_path)
        elif fmt == "json":
            with open(output_path, 'w') as f:
                json.dump(df.to_dict(orient="records"), f, indent=2)
        else:
            raise ValueError(f"不支持的格式: {fmt}")
        
        print(f"GSS完整历史已导出至: {output_path}")
        return output_path
    
    def release(self):
        """释放资源（保持不变）"""
        for hook in self.hooks:
            hook.remove()



def setup_logging(logfile):
    """初始化日志配置"""
    log_dir = os.path.dirname(logfile)
    os.makedirs(log_dir, exist_ok=True)
    
    logger.add(
        logfile,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        rotation="10 MB",
        compression="zip",
        enqueue=True  # 线程安全写入
    )

# ----------------- 补丁版量化器定义 -----------------
class PatchedActivationQuantizer(ActivationQuantizer):
    """修复动态量化上下文传递问题的量化器"""
    def _forward_hook(self, module: nn.Module, inputs, outputs, layer_id: str):
        # 添加层标识传递逻辑
        module.current_layer_id = layer_id  # 写入模块上下文
        return super()._forward_hook(module, inputs, outputs, layer_id)

class DynamicQuantManager:
    def __init__(self, model, args):
        self.args = args
        self.step = 0
        
        # 初始化量化器
        self.quantizer = PatchedActivationQuantizer(bits=self.args.bits_low)  # 使用修补版
        self.quantizer.register_hooks(model)
        
        # 初始化GSS监控
        self.gss_monitor = GSSMonitor(model)
        
        # 状态记录
        self.prev_gss = defaultdict(float)
        self.current_bits = defaultdict(int)

        # 新增量化历史记录
        self.quant_history = defaultdict(list)  
    
    def _should_use_high_bit(self, module_name):
        """动态量化决策逻辑"""
        current_gss = self.gss_monitor.history[module_name]['current']
        delta = current_gss - self.prev_gss.get(module_name, 1.0)
        
        # 决策条件
        condition1 = current_gss > 2.0
        condition2 = delta > 0.5
        return condition1 or condition2
    
    def update_quant_policy(self):
    
        """每迭代更新量化策略"""
        self.step += 1
        
        # 前100步保持self.args.bits_low
        if self.step < 100:
            for name in self.gss_monitor.history:
                self.current_bits[name] = self.args.bits_low
            return
        
        # 获取最新GSS数据
        gss_data = self.gss_monitor.log_step()
        # 动态调整策略
        for module_name, gss in gss_data.items():
            #print(module_name, gss)
            if self._should_use_high_bit(module_name):
                self.current_bits[module_name] = self.args.bits_high
            else:
                self.current_bits[module_name] = self.args.bits_low
            
            # 更新历史记录
            self.prev_gss[module_name] = gss

        # 新增量化状态记录
        current_bit_dict = {name: bits for name, bits in self.current_bits.items()}
        for name in self.gss_monitor.history:
            self.quant_history[name].append(current_bit_dict.get(name, self.args.bits_low))
    
    def apply_quantization(self, x, layer_id):
        """应用动态量化（需在前向传播中调用）"""
        if not self.args.dynamic_quant:
            return x
        
        # 获取当前位宽
        bits = self.current_bits.get(layer_id, self.args.bits_low)
        
        # 更新量化器配置
        self.quantizer.bits = bits
        return self.quantizer._quantize(x, layer_id)
    
    def get_high_precision_modules(self, threshold=None):
        """
        获取当前使用高精度的模块列表
        :param threshold: 可选的自定义阈值，默认使用args.bits_high
        """
        threshold = threshold or self.args.bits_high
        return [name for name, bits in self.current_bits.items() if bits >= threshold]
    
    def print_quant_status(self, interval=50):
        """实时打印量化状态（建议每50步调用一次）"""
        if self.step % interval != 0:
            return
        
        high_prec_modules = self.get_high_precision_modules()
        print(f"\nStep {self.step} 量化状态:")
        print(f"高精度模块数量: {len(high_prec_modules)}/{len(self.current_bits)}")
        print("当前高精度模块示例:")
        for name in high_prec_modules[:3]:  # 显示前3个避免刷屏
            print(f" - {name} (bits={self.current_bits[name]})")
    
    def export_quant_history(self, fmt="csv"):
        """导出量化历史数据"""
        data = []
        for module, bits_list in self.quant_history.items():
            for step, bits in enumerate(bits_list):
                data.append({
                    "module": module,
                    "step": step,
                    "quant_bits": bits,
                    "is_high_precision": bits >= self.args.bits_high
                })
        
        df = pd.DataFrame(data)
        path = os.path.join(self.args.save_dir, f"quant_history.{fmt}")
        if fmt == "csv":
            df.to_csv(path, index=False)
        elif fmt == "parquet":
            df.to_parquet(path)
        return path
    
    def release(self):
        self.quantizer.remove_hooks()
        self.gss_monitor.release()

class RobustDynamicQuantManager(DynamicQuantManager):
    def __init__(self, model, args):
        super().__init__(model, args)
        
        # 增强安全机制
        self.lock_counter = defaultdict(int)  # 量化位宽切换锁
        self.quant_apply_count = 0  # 量化应用计数器
    
    def update_quant_policy(self):
        """增强策略更新逻辑"""
        self.step += 1
        
        # 第一阶段：前100步固定策略
        if self.step < 100:
            new_bits = {name: self.args.bits_low for name in self.gss_monitor.history}
        
        # 第二阶段：动态调整
        else:
            new_bits = {}
            gss_data = self.gss_monitor.log_step()
            
            for name, gss in gss_data.items():
                # 防抖动锁机制
                if self.lock_counter[name] > 0:
                    self.lock_counter[name] -= 1
                    new_bits[name] = self.current_bits[name]
                    continue
                
                # 阈值判断（增强版）
                should_high = self._enhanced_threshold_check(name, gss)
                new_bit = self.args.bits_high if should_high else self.args.bits_low
                
                # 记录切换事件
                if new_bit != self.current_bits.get(name, self.args.bits_low):
                    print(f"🔀 层 {name} 位宽切换: {self.current_bits.get(name)}→{new_bit}")
                    self.lock_counter[name] = 3  # 锁定3步防止抖动
                
                new_bits[name] = new_bit
        
        # 原子性更新
        self.current_bits.clear()
        self.current_bits.update(new_bits)
    
    def _enhanced_threshold_check(self, name, current_gss):
        """增强型阈值判断逻辑"""
        # 历史趋势分析
        history = self.gss_monitor.full_history.get(name, [])
        if len(history) >= 5:
            moving_avg = sum(history[-5:])/5
            trend = current_gss - moving_avg
        else:
            trend = 0
        
        # 动态阈值调整
        base_threshold = 2.0
        delta_threshold = 0.5
        
        # 条件判断
        cond1 = current_gss > base_threshold
        cond2 = trend > delta_threshold  # 持续上升趋势
        
        return cond1 or cond2
    
    def apply_quantization(self, x, layer_id):
        """带防护机制的量化应用"""
        if layer_id not in self.current_bits:
            print(f"🆔 未识别的层ID: {layer_id}")
            return x
        
        # 强制执行量化
        self.quant_apply_count += 1
        try:
            return super().apply_quantization(x, layer_id)
        except Exception as e:
            print(f"🔥 量化失败 @ {layer_id}: {str(e)}")
            return x  # 失败时返回原张量

def visualize_quant_changes(manager):
    plt.figure(figsize=(14, 6))
    
    # 量化位宽变化曲线
    for name, bits_list in manager.quant_history.items():
        plt.plot(bits_list, label=name, alpha=0.6)
    
    plt.title("Quantization Bitwidth Dynamics")
    plt.xlabel("Training Step")
    plt.ylabel("Quantization Bits")
    plt.grid(True)
    plt.savefig(os.path.join(args.save_dir, "quant_bits_evolution.pdf"))
    

@torch.no_grad()
def evaluate_model(model, preprocess_batched, pad_idx, global_rank, world_size, device, batch_size):
    _time = time.time()
    val_data = datasets.load_dataset("./glue/sst2", split="validation", streaming=True) #DGX
    val_data = val_data.shuffle(seed=42)
    logger.info(f"Loaded validation dataset in {time.time() - _time:.2f} seconds")

    if not args.single_gpu:
        val_data = datasets.distributed.split_dataset_by_node(val_data, rank=global_rank, world_size=world_size)

    val_data_mapped = val_data.map(
        preprocess_batched,
        batched=True,
        remove_columns=["text", "timestamp", "url"],
    )
    val_data_mapped.batch = lambda batch_size: training_utils.batch_fn(val_data_mapped, batch_size)

    target_eval_tokens = 10_000_000
    evaluated_on_tokens = 0
    total_loss = torch.tensor(0.0).to(device)
    total_batches = 1
    logger.info(f"Eval set prepared in {time.time() - _time:.2f} seconds")

    for batch in val_data_mapped.batch(batch_size=batch_size):
        if evaluated_on_tokens > target_eval_tokens:
            break
        total_batches += 1

        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach()

        evaluated_on_tokens += (batch["input_ids"] != pad_idx).sum().item() * world_size

    total_loss = total_loss / total_batches

    # Gather losses across all GPUs
    gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, total_loss)
    total_loss = sum([t.item() for t in gathered_losses]) / world_size

    return total_loss, evaluated_on_tokens


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
        
    assert "LOCAL_RANK" in os.environ, "torchrun should set LOCAL_RANK"
    global_rank = int(os.environ['RANK'])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    logger.info(f"Global rank {global_rank}, local rank {local_rank}, device: {torch.cuda.current_device()}")

    dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)
    logger.info("Process group initialized")
    device = f"cuda:{local_rank}"

    if args.total_batch_size is not None:
        if args.gradient_accumulation is None:
            assert args.total_batch_size % world_size == 0, "total_batch_size must be divisible by world_size"
            args.gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
            assert args.gradient_accumulation > 0, "gradient_accumulation must be greater than 0"

    assert args.gradient_accumulation * args.batch_size * world_size == args.total_batch_size, \
        "gradient_accumulation * batch_size * world_size must be equal to total_batch_size"

    # turn off logger
    if global_rank != 0: logger.remove()
        
    logger.info(f"Using dist with rank {global_rank} (only rank 0 will log)")
    logger.info("*" * 40)
    logger.info(f"Starting training with the arguments")
    for k, v in vars(args).items():
        logger.info(f"{k:30} {v}")
    logger.info("*" * 40)

    data = datasets.load_dataset("./glue/sst2", split="train", streaming=True)

    seed_for_shuffle = 42 
    
    logger.info(f"Shuffling data with seed {seed_for_shuffle}")
    data: datasets.Dataset = data.shuffle(seed=seed_for_shuffle)
    if not args.single_gpu:
        data = datasets.distributed.split_dataset_by_node(
            data, rank=global_rank, world_size=world_size,
        )
    # it doesn't matter which tokenizer we use, because we train from scratch
    # T5 tokenizer was trained on C4 and we are also training on C4, so it's a good choice
    # tokenizer = AutoTokenizer.from_pretrained("/data/pretrained_models/t5-base", model_max_length=args.max_length)

    # 使用官方仓库 ID，会自动下载并缓存到本地
    tokenizer = AutoTokenizer.from_pretrained(
        "t5-base",  # 这是 T5-base 模型在 Hub 上的标准名称
        model_max_length=args.max_length
    )

    def preprocess_batched(batch):
        batch = tokenizer(
            batch["text"],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return batch

    dataset = PreprocessedIterableDataset(data, tokenizer, batch_size=args.batch_size, max_length=args.max_length)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.workers)

    model_config = AutoConfig.from_pretrained(args.model_config)
    if args.use_hf_model:
        model: HF_LlamaForCausalLM = AutoModelForCausalLM.from_config(model_config)
    else:
        model = LlamaForCausalLM(model_config)

    if args.activation_checkpointing:
        model.gradient_checkpointing_enable()

    global_step = 0
    update_step = 0
    beginning_step = 0
    tokens_seen = 0
    tokens_seen_before = 0

    if args.continue_from is not None:
        logger.info("*" * 40)
        logger.info(f"Loading model from {args.continue_from}")
        checkpoint_path = os.path.join(args.continue_from, "pytorch_model.bin")
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
        logger.info(f"Model successfully loaded (strict=True policy)")

        if os.path.exists(os.path.join(args.continue_from, "training_state.json")):
            logger.info(f"Loading training state like global_step, update_step, and tokens_seen from {args.continue_from}")
            with open(os.path.join(args.continue_from, "training_state.json")) as f:
                _old_state = json.load(f)
            global_step = _old_state["global_step"]
            update_step = _old_state["update_step"]
            tokens_seen = _old_state["tokens_seen"]
            tokens_seen_before = _old_state["tokens_seen_before"]
            logger.info(f"global_step       : {global_step}")
            logger.info(f"update_step       : {update_step}")
            logger.info(f"tokens_seen       : {tokens_seen}")
            logger.info(f"tokens_seen_before: {tokens_seen_before}")
            logger.info(f"Will train for {args.num_training_steps - update_step} update steps")
        else:
            logger.warning(f"Did not find training state in {args.continue_from}, global step will start from zero")
        logger.info("*" * 40)


    if args.dtype in ["bf16", "bfloat16"]:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device, dtype=torch.float32)
        
    #model = torch.compile(model)
    logfile = None
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        logfile = os.path.join(args.save_dir, "main.log")
        # create the log file "main.log" inside it, and wipe it clean
        with open(logfile, "w") as f:
            pass

    n_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    run_config = dict(vars(args))
    run_config.update({
        "max_lr": run_config.pop("lr"),  # rename lr to max_lr to avoid conflicts with scheduler
        "total_params_M": n_total_params / 1_000_000,
        "dataset": './glue/sst2',
        "model": model_config.to_dict(),
        "world_size": world_size,
        "device": str(device),
    })

    if global_rank == 0:
        # fix tqdm visual length to 80 so that the progress bar
        # doesn't jump around when changing from external display to laptop
        pbar = tqdm(total=args.num_training_steps - update_step, desc="Update steps", ncols=80)
    
    if 'galore' in args.optimizer.lower():
        # make parameters with "rank" to a single group, if param_name has "mlp" or "attn"
        galore_params = []
        target_modules_list = ["attn", "mlp"]
        for module_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            if not any(target_key in module_name for target_key in target_modules_list):
                continue
            
            print('enable GaLore for weights in module: ', module_name)
            galore_params.append(module.weight)
        id_galore_params = [id(p) for p in galore_params]
        # make parameters without "rank" to another group
        regular_params = [p for p in model.parameters() if id(p) not in id_galore_params]
        # then call galore_adamw
        param_groups = [{'params': regular_params}, 
                        {'params': galore_params, 'rank': args.rank, 'update_proj_gap': args.update_proj_gap, 'scale': args.galore_scale, 'proj_type': args.proj_type}]
        
    # print params and trainable params
    logger.info(f"\n{model}\n")
    logger.info(f"Total params: {sum(p.numel() for p in model.parameters()) / 1_000_000:.2f}M")
    logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000:.2f}M")
    if 'galore' in args.optimizer.lower():
        logger.info(f"Total params with GaLore enabled: {sum(p.numel() for p in galore_params) / 1_000_000:.2f}M")
    logger.info(f"Saving model to {args.save_dir} every {args.save_every} update steps")

    
    layer_wise_flag = False
    if args.optimizer.lower() == "adam":
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == "galore_adamw":
        # redefine way to call galore_adamw
        optimizer = GaLoreAdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    # implement sgd
    elif args.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(trainable_params, lr=args.lr, weight_decay=args.weight_decay, momentum=args.beta1)
    # implement adafactor
    elif args.optimizer.lower() == "adafactor":
        args.beta1 = None if args.beta1 == 0.0 else args.beta1
        optimizer = transformers.optimization.Adafactor(
            trainable_params,
            lr=args.lr,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=args.beta1,
            weight_decay=args.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    # low-rank adafactor
    elif args.optimizer.lower() == "galore_adafactor":
        args.beta1 = None if args.beta1 == 0.0 else args.beta1
        optimizer = GaLoreAdafactor(
            param_groups,
            lr=args.lr,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=args.beta1,
            weight_decay=args.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    # 8-bit Adam
    elif args.optimizer.lower() == "adam8bit":
        optimizer = bnb.optim.Adam8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == "galore_adamw8bit":
        optimizer = GaLoreAdamW8bit(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer.lower() == 'galore_adamw8bit_per_layer':
        # TODO: seems scheduler call twice in one update step, need to check, for now double the num_training_steps, warmup_steps and update_proj_gap
        optimizer_dict = {}
        for p in model.parameters():
            if p.requires_grad:
                if id(p) in id_galore_params:
                    optimizer_dict[p] = GaLoreAdamW8bit([{'params': [p], 'rank': args.rank, 'update_proj_gap': args.update_proj_gap * 2, 'scale': args.galore_scale, 'proj_type': args.proj_type}], lr=args.lr, weight_decay=args.weight_decay)
                else:
                    optimizer_dict[p] = bnb.optim.Adam8bit([p], lr=args.lr, weight_decay=args.weight_decay)

        # get scheduler dict
        scheduler_dict = {}
        for p in model.parameters():
            if p.requires_grad:
                scheduler_dict[p] = training_utils.get_scheculer(
                    optimizer=optimizer_dict[p],
                    scheduler_type=args.scheduler,
                    num_training_steps=args.num_training_steps * 2,
                    warmup_steps=args.warmup_steps * 2,
                    min_lr_ratio=args.min_lr_ratio,
                )

        def optimizer_hook(p):
            if p.grad is None: 
                return
            optimizer_dict[p].step()
            optimizer_dict[p].zero_grad()
            scheduler_dict[p].step()

        # Register the hook onto every parameter
        for p in model.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(optimizer_hook)
                
        layer_wise_flag = True
        
    else:
        raise ValueError(f"Optimizer {args.optimizer} not supported")

    if not layer_wise_flag:
        scheduler = training_utils.get_scheculer(
            optimizer=optimizer,
            scheduler_type=args.scheduler,
            num_training_steps=args.num_training_steps,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
        )

    if not args.single_gpu:
        model: LlamaForCausalLM = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=True ,
        )
    

    # 初始化量化器
    #quantizer = ActivationQuantizer(bits=args.quant_bits, quant_layers=['mlp', "attn"])
    
    # 注册钩子到所有需要量化的层
    #quantizer.register_hooks(model)
    
    

    loss = None
    
    logfile = None
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        logfile = os.path.join(args.save_dir, "main.log")
        # create the log file "main.log" inside it, and wipe it clean
        with open(logfile, "w") as f:
            pass

    # global steps and others are defined above
    pad_idx = tokenizer.pad_token_id
    update_time = time.time()
    local_step = 0  # when continue_from is used, local_step != global_step

    # ##############################
    # TRAINING LOOP
    # we'll never go through all the data, so no need for epochs
    # ##############################
    
    lossf = torch.tensor(0.0, dtype=torch.float32).to(device)

    # 在训练循环前初始化
    setup_logging(logfile)

    for batch_idx, batch in enumerate(dataloader):

        if global_step % 100 == 0:
            torch.cuda.empty_cache()

        global_step += 1
        local_step += 1

        if update_step > args.num_training_steps:
            logger.info(f"Reached max number of update steps (f{args.num_training_steps}). Stopping training.")
            print(f"Rank {global_rank} stopping training.")
            break

        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        tokens_seen += (batch["input_ids"] != pad_idx).sum().item() * world_size


        loss = model(**batch, labels=labels).loss
        scaled_loss = loss / args.gradient_accumulation
        lossf += scaled_loss.detach()
        scaled_loss.backward()

        if update_step == 0:
            gss_monitor = GSSMonitor(model, log_dir=args.save_dir)
            quant_manager = RobustDynamicQuantManager(model, args)


        
        # 定期保存
        if update_step % 100 == 0:
            quant_manager.export_quant_history()
        
        gathered_losses = [torch.zeros_like(lossf) for _ in range(world_size)]
        dist.all_gather(gathered_losses, lossf)
        lossf = sum([t.item() for t in gathered_losses]) / world_size


        if global_step % args.gradient_accumulation != 0:
            continue


        # The below code is only executed during the update step
        
        # add grad clipping
        if args.grad_clipping != 0.0: torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clipping)

        if global_rank == 0: pbar.update(1)
        
        if not layer_wise_flag:
            optimizer.step()


        # 更新量化策略并监控
        quant_manager.update_quant_policy()
        quant_manager.print_quant_status(interval=20)  # 每50步打印状态
        # GSS
        gss_data = gss_monitor.log_step()
        if update_step % 200 == 0 and global_rank == 0:
            # 高效构建日志消息
            with logger.catch():  # 自动捕获异常
                logger.opt(colors=True).info(
                    "<cyan>\nStep {} GSS Report:</cyan>", 
                    update_step
                )
                for module, gss in gss_data.items():
                    status = "<red>↑↑</red>" if gss > 2.0 else "<green>↓↓</green>" if gss < 0.5 else ""
                    logger.opt(colors=True).info(
                        "<magenta>{:<30}</magenta> <yellow>{:.3f}</yellow> {}", 
                        module[:30], 
                        gss, 
                        status
                    )

        # 每100步保存历史
        if batch_idx % 100 == 0:
            quant_manager.gss_monitor.export_history()

        # 记录梯度及量化信息
        #gss_data, quant_bits = quantizer.log_step()
        
        # 可视化监测样例
        '''
        if batch_idx % 100 == 0:
            print(f"Step {batch_idx} 量化位宽分布:")
            for layer, bits in quant_bits.items():
                print(f" - {layer}: {bits}bit")'''
                
        if not layer_wise_flag:
            scheduler.step()
            optimizer.zero_grad()
    

        update_step += 1
        update_time = time.time() - update_time

        # save checkpoint by save_every
        if local_step > args.gradient_accumulation and update_step % args.save_every == 0 and global_rank == 0:
            current_model_directory = f"{args.save_dir}/model_{update_step}"
            logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
            os.makedirs(args.save_dir, exist_ok=True)
            model.module.save_pretrained(current_model_directory, max_shard_size='100GB')

            optimizer_checkpoint = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "update_step": update_step,
                "global_step": global_step,
                "config": run_config,
                "dtype": args.dtype,
            }
            torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

            training_state_checkpoint = {
                "global_step": global_step,
                "update_step": update_step,
                "tokens_seen": tokens_seen,
                "tokens_seen_before": tokens_seen_before,
                "update_time": update_time,
            }
            with open(f"{current_model_directory}/training_state.json", "w") as f:
                json.dump(training_state_checkpoint, f, indent=4)
                

        # evaluation
        if update_step % args.eval_every == 0:
            logger.info(f"Performing evaluation at step {update_step}")
            total_loss, evaluated_on_tokens = evaluate_model(
                model, preprocess_batched, pad_idx, global_rank, world_size, device, args.batch_size
            )
            logger.info(f"Eval loss at step {update_step}: {total_loss}")
            if global_rank == 0:
                if logfile is not None:
                    with open(logfile, "a") as f:
                        f.write(f"Eval loss at step {update_step}: {total_loss}\n")

        if not layer_wise_flag:
            lr = optimizer.param_groups[0]["lr"]
        else:
            lr = list(optimizer_dict.values())[0].param_groups[0]["lr"]
        
        if global_rank == 0:
            if logfile is not None:
                with open(logfile, "a") as f:
                    f.write(f"step {update_step} loss {lossf:.8f} lr {lr:.8f}\n")
        lossf = torch.tensor(0.0, dtype=torch.float32).to(device)
        tokens_in_update = tokens_seen - tokens_seen_before
        tokens_seen_before = tokens_seen
        batches_in_update = args.gradient_accumulation * world_size

        update_time = time.time()
    gss_monitor.export_history(fmt="parquet")  # 导出为Parquet格式
    gss_monitor.export_history(fmt="csv")      # 同时导出CSV格式
    gss_monitor.release()
    # ##############################
    # END of training loop
    # ##############################
    logger.info("Training finished")
    if global_rank == 0: pbar.close()

    current_model_directory = f"{args.save_dir}/model_{update_step}"
    if global_rank == 0 and not os.path.exists(current_model_directory):
        logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
        os.makedirs(args.save_dir, exist_ok=True)
        model.module.save_pretrained(current_model_directory)

        optimizer_checkpoint = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "update_step": update_step,
            "global_step": global_step,
            "config": run_config,\
            "dtype": args.dtype,
        }
        torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

        training_state_checkpoint = {
            "global_step": global_step,
            "update_step": update_step,
            "tokens_seen": tokens_seen,
            "tokens_seen_before": tokens_seen_before,
            "update_time": update_time,
        }
        with open(f"{current_model_directory}/training_state.json", "w") as f:
            json.dump(training_state_checkpoint, f, indent=4)

    # Final evaluation
    logger.info("Running final evaluation")
    model.eval()
    del loss, optimizer, scheduler
    import gc; gc.collect()
    torch.cuda.empty_cache()

    total_loss, evaluated_on_tokens = evaluate_model(
        model, preprocess_batched, pad_idx, global_rank, world_size, device, args.batch_size
    )

    if global_rank == 0:
        logger.info(f"Final eval loss: {total_loss}")

    logger.info("Script finished successfully")
    print(f"Rank {global_rank} finished successfully")
    visualize_quant_changes(quant_manager)


if __name__ == "__main__":
    print("Starting script")
    args = parse_args(None)
    main(args)
