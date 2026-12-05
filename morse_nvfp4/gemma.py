"""Gemma-3-1B Megatron-Bridge provider with Hugging Face alignment and TE fused GeGLU.

Aligns two minor differences in Megatron Bridge 0.6.2 with Hugging Face Gemma-3:
  1. Scales token embeddings by BF16(sqrt(hidden_size)) (= 34.0 at 1152) rather than FP32 33.94.
  2. Sets post-attention and post-MLP RMSNorm epsilon to config.layernorm_epsilon (1e-6 instead of 1e-5).
Runs the tanh-GeGLU MLP activation via Transformer Engine's fused geglu/dgeglu kernels.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import transformer_engine_torch as tex
from megatron.bridge.models.common.te_layers import TERowParallelLinearLayerNorm
from megatron.bridge.models.gemma.gemma3_provider import Gemma3LanguageModelEmbedding, Gemma3ModelProvider
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.transformer.mlp import MLP


class GemmaEmbedding(Gemma3LanguageModelEmbedding):
    """Token embedding multiplied by HF's BF16-rounded sqrt(hidden_size)."""

    def forward(self, input_ids, position_ids, tokentype_ids=None):
        return LanguageModelEmbedding.forward(self, input_ids, position_ids, tokentype_ids) * self.embed_scale


class TEGeGLU(torch.autograd.Function):
    """GELU(a) * b (tanh GELU on the first half of the last dimension) using TE fused kernels."""

    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        return tex.geglu(x, None)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return tex.dgeglu(grad.contiguous(), x, None)


def te_geglu(x):
    return TEGeGLU.apply(x)


@dataclass
class GemmaModelProvider(Gemma3ModelProvider):
    def __post_init__(self):
        self.use_te_activation_func, self.bias_activation_fusion = True, False
        super().__post_init__()

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        if (self.activation_func is not torch.nn.functional.gelu or not self.gated_linear_unit
                or self.add_bias_linear or not self.use_te_activation_func or self.bias_activation_fusion
                or self.activation_func_clamp_value is not None or self.glu_linear_offset != 0.0):
            raise ValueError("Gemma's MLP requires gated tanh GeGLU on TE fused kernels without bias or clamp")
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        if hasattr(model, "embedding"):
            model.embedding.__class__ = GemmaEmbedding
            model.embedding.embed_scale = float(torch.tensor(self.hidden_size ** .5).to(torch.bfloat16))
        for module in model.modules():
            if isinstance(module, TERowParallelLinearLayerNorm):
                module.post_layernorm.eps = self.layernorm_epsilon
        mlps = [module for module in model.modules() if isinstance(module, MLP)]
        if len(mlps) != self.num_layers:
            raise RuntimeError(f"expected one MLP per layer ({self.num_layers}), found {len(mlps)}")
        for mlp in mlps:
            mlp.activation_func = te_geglu
        return model
