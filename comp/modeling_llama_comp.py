"""
CoMP: 支持算子级精度控制的 LLaMA 模型

核心修改:
1. 每个 Linear 层支持独立的精度配置
2. 每个 Norm 层支持独立的精度配置  
3. 提供 apply_precision_plan() 接口应用精度计划
4. 支持运行时动态切换精度
"""

import math
from typing import List, Optional, Tuple, Union, Dict

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss
# 标准混合精度训练：前向和反向都在低精度，配合 GradScaler 使用

from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging
from transformers.models.llama.configuration_llama import LlamaConfig


logger = logging.get_logger(__name__)


def _make_causal_mask(
    input_ids_shape: torch.Size, dtype: torch.dtype, device: torch.device, past_key_values_length: int = 0
):
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.tensor(torch.finfo(dtype).min, device=device), device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len
    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
    inverted_mask = 1.0 - expanded_mask
    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)


class CoMPLinear(nn.Linear):
    """
    支持动态精度切换的 Linear 层
    
    标准混合精度策略 (配合 GradScaler 使用):
    - 主参数始终保持 FP32 (用于梯度累积)
    - 前向传播: 输入和权重临时转为低精度计算
    - 反向传播: 梯度在低精度计算，通过 .to() 自动转为 FP32 累积
    - 需要配合 GradScaler 使用来防止梯度下溢
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = False, name: str = ""):
        super().__init__(in_features, out_features, bias)
        self.comp_name = name
        self.comp_precision = "fp32"  # 默认 FP32
    
    def set_precision(self, precision: str):
        """设置计算精度"""
        assert precision in ["fp16", "fp32", "bf16"], f"Invalid precision: {precision}"
        self.comp_precision = precision
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        if self.comp_precision == "fp16":
            x_low = x.half()
            w_low = self.weight.half()
            b_low = self.bias.half() if self.bias is not None else None
            out = nn.functional.linear(x_low, w_low, b_low)
            return out  # 保持 FP16
        elif self.comp_precision == "bf16":
            x_low = x.bfloat16()
            w_low = self.weight.bfloat16()
            b_low = self.bias.bfloat16() if self.bias is not None else None
            out = nn.functional.linear(x_low, w_low, b_low)
            return out
        else:
            # FP32: 计算后转回输入 dtype，保持数据流 dtype 一致
            out = nn.functional.linear(x.float(), self.weight, self.bias)
            return out.to(input_dtype)


class CoMPRMSNorm(nn.Module):
    """
    支持动态精度切换的 RMSNorm
    
    标准混合精度策略 (配合 GradScaler 使用):
    - 主参数 (weight) 始终保持 FP32
    - 前向/反向: 在指定精度下计算
    """
    
    def __init__(self, hidden_size: int, eps: float = 1e-6, name: str = ""):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.comp_name = name
        self.comp_precision = "fp32"  # Norm 默认 FP32
    
    def set_precision(self, precision: str):
        """设置计算精度"""
        assert precision in ["fp16", "fp32", "bf16"], f"Invalid precision: {precision}"
        self.comp_precision = precision
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        if self.comp_precision == "fp16":
            hidden_low = hidden_states.half()
            variance = hidden_low.pow(2).mean(-1, keepdim=True)
            hidden_normed = hidden_low * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight.half() * hidden_normed
        elif self.comp_precision == "bf16":
            hidden_low = hidden_states.bfloat16()
            variance = hidden_low.pow(2).mean(-1, keepdim=True)
            hidden_normed = hidden_low * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight.bfloat16() * hidden_normed
        else:
            # FP32: 计算后转回输入 dtype，保持数据流 dtype 一致
            hidden_fp32 = hidden_states.float()
            variance = hidden_fp32.pow(2).mean(-1, keepdim=True)
            hidden_normed = hidden_fp32 * torch.rsqrt(variance + self.variance_epsilon)
            out = self.weight * hidden_normed
            return out.to(input_dtype)


class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
        self.register_buffer("inv_freq", inv_freq)

        self.max_seq_len_cached = max_position_embeddings
        t = torch.arange(self.max_seq_len_cached, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len > self.max_seq_len_cached:
            self.max_seq_len_cached = seq_len
            t = torch.arange(self.max_seq_len_cached, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
            self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    cos = cos.squeeze(1).squeeze(0)
    sin = sin.squeeze(1).squeeze(0)
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class CoMPLlamaMLP(nn.Module):
    """支持 CoMP 精度控制的 MLP"""
    
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        
        # 使用 CoMPLinear
        self.gate_proj = CoMPLinear(hidden_size, intermediate_size, bias=False, 
                                     name=f"model.layers.{layer_idx}.mlp.gate_proj")
        self.down_proj = CoMPLinear(intermediate_size, hidden_size, bias=False,
                                     name=f"model.layers.{layer_idx}.mlp.down_proj")
        self.up_proj = CoMPLinear(hidden_size, intermediate_size, bias=False,
                                   name=f"model.layers.{layer_idx}.mlp.up_proj")
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        gate_out = self.act_fn(self.gate_proj(x))
        up_out = self.up_proj(x)
        # 确保乘法时 dtype 一致
        hidden = gate_out * up_out.to(gate_out.dtype)
        return self.down_proj(hidden)
    
    def set_precision(self, precision: str):
        """批量设置 MLP 中所有 Linear 的精度"""
        self.gate_proj.set_precision(precision)
        self.down_proj.set_precision(precision)
        self.up_proj.set_precision(precision)


class CoMPLlamaAttention(nn.Module):
    """支持 CoMP 精度控制的 Attention"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.max_position_embeddings = config.max_position_embeddings

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        
        # 使用 CoMPLinear
        self.q_proj = CoMPLinear(self.hidden_size, self.num_heads * self.head_dim, bias=False,
                                  name=f"model.layers.{layer_idx}.self_attn.q_proj")
        self.k_proj = CoMPLinear(self.hidden_size, self.num_heads * self.head_dim, bias=False,
                                  name=f"model.layers.{layer_idx}.self_attn.k_proj")
        self.v_proj = CoMPLinear(self.hidden_size, self.num_heads * self.head_dim, bias=False,
                                  name=f"model.layers.{layer_idx}.self_attn.v_proj")
        self.o_proj = CoMPLinear(self.num_heads * self.head_dim, self.hidden_size, bias=False,
                                  name=f"model.layers.{layer_idx}.self_attn.o_proj")
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        # 使用 scaled_dot_product_attention (更高效)
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states, key_states, value_states, dropout_p=0.0, is_causal=True,
        )

        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        # 确保输出与输入 dtype 一致
        attn_output = attn_output.to(hidden_states.dtype)

        return attn_output, None, past_key_value
    
    def set_precision(self, precision: str):
        """批量设置 Attention 中所有 Linear 的精度"""
        self.q_proj.set_precision(precision)
        self.k_proj.set_precision(precision)
        self.v_proj.set_precision(precision)
        self.o_proj.set_precision(precision)


class CoMPLlamaDecoderLayer(nn.Module):
    """支持 CoMP 精度控制的 Decoder Layer"""
    
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        
        self.self_attn = CoMPLlamaAttention(config=config, layer_idx=layer_idx)
        self.mlp = CoMPLlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            layer_idx=layer_idx,
        )
        
        # 使用 CoMPRMSNorm
        self.input_layernorm = CoMPRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps,
            name=f"model.layers.{layer_idx}.input_layernorm"
        )
        self.post_attention_layernorm = CoMPRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps,
            name=f"model.layers.{layer_idx}.post_attention_layernorm"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        # 【关键】确保 residual 连接时 dtype 匹配
        hidden_states = residual + hidden_states.to(residual.dtype)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        # 【关键】确保 residual 连接时 dtype 匹配
        hidden_states = residual + hidden_states.to(residual.dtype)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)

        return outputs


class CoMPLlamaPreTrainedModel(PreTrainedModel):
    config_class = LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["CoMPLlamaDecoderLayer"]

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, CoMPLinear)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class CoMPLlamaModel(CoMPLlamaPreTrainedModel):
    """支持 CoMP 精度控制的 LlamaModel"""
    
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        
        # 使用 CoMP 版本的 DecoderLayer
        self.layers = nn.ModuleList([
            CoMPLlamaDecoderLayer(config, layer_idx=i) 
            for i in range(config.num_hidden_layers)
        ])
        
        self.norm = CoMPRMSNorm(config.hidden_size, eps=config.rms_norm_eps, name="model.norm")

        self.gradient_checkpointing = False
        self.post_init()

    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        combined_attention_mask = None
        if input_shape[-1] > 1:
            combined_attention_mask = _make_causal_mask(
                input_shape,
                inputs_embeds.dtype,
                device=inputs_embeds.device,
                past_key_values_length=past_key_values_length,
            )

        if attention_mask is not None:
            expanded_attn_mask = _expand_mask(attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1]).to(
                inputs_embeds.device
            )
            combined_attention_mask = (
                expanded_attn_mask if combined_attention_mask is None else expanded_attn_mask + combined_attention_mask
            )

        return combined_attention_mask

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        seq_length_with_past = seq_length
        past_key_values_length = 0

        if past_key_values is not None:
            past_key_values_length = past_key_values[0][0].shape[2]
            seq_length_with_past = seq_length_with_past + past_key_values_length

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length_with_past), dtype=torch.bool, device=inputs_embeds.device)
        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        )

        hidden_states = inputs_embeds

        if self.gradient_checkpointing and self.training:
            if use_cache:
                use_cache = False

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, output_attentions, None)
                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    attention_mask,
                    position_ids,
                    None,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class CoMPLlamaForCausalLM(CoMPLlamaPreTrainedModel):
    """
    支持 CoMP 精度控制的 LlamaForCausalLM
    
    关键接口:
    - apply_precision_plan(plan): 应用精度计划
    - get_all_comp_modules(): 获取所有支持精度控制的模块
    """
    
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.model = CoMPLlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_all_comp_modules(self) -> Dict[str, nn.Module]:
        """获取所有支持精度控制的模块"""
        modules = {}
        
        for name, module in self.named_modules():
            if isinstance(module, (CoMPLinear, CoMPRMSNorm)):
                modules[module.comp_name] = module
        
        return modules
    
    def apply_precision_plan(self, precision_plan):
        """
        应用精度计划到模型
        
        Args:
            precision_plan: PrecisionPlan 实例或 dict {op_name: precision}
        """
        if hasattr(precision_plan, 'operators'):
            # PrecisionPlan 对象
            plan_dict = {
                op_info.name: op_info.precision.value 
                for op_info in precision_plan.operators.values()
            }
        else:
            # 直接是 dict
            plan_dict = precision_plan
        
        comp_modules = self.get_all_comp_modules()
        
        for op_name, precision in plan_dict.items():
            if op_name in comp_modules:
                comp_modules[op_name].set_precision(precision)
    
    def set_all_precision(self, precision: str):
        """设置所有 CoMP 模块为同一精度"""
        for module in self.get_all_comp_modules().values():
            module.set_precision(precision)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        # 【关键】确保 hidden_states 与 lm_head 的 dtype 匹配
        logits = self.lm_head(hidden_states.to(self.lm_head.weight.dtype))

        loss = None
        if labels is not None:
            # 【关键】Loss 计算在 FP32 下进行，确保数值稳定
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -1].unsqueeze(-1)

        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update({
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
        })
        return model_inputs
