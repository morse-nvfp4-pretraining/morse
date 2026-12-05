"""Dense model specifications (Qwen3.5-0.8B, Llama-3.2-1B, Gemma-3-1B), Megatron providers, and HF weight mapping.

Contracts and parameter inventories require no CUDA or Megatron dependencies; provider construction and Hugging Face
config/mapping import their dependencies lazily on use.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_model_id: str
    hf_revision: str
    num_layers: int
    hidden_size: int
    ffn_hidden_size: int
    num_attention_heads: int
    num_query_groups: int
    kv_channels: int
    vocab_size: int
    eos_token_id: int
    max_sequence_length: int
    rotary_base: int
    hybrid: bool = False
    family: str = "qwen"
    qk_layernorm: bool = True
    layernorm_epsilon: float = 1e-6
    rope_scaling_factor: float | None = None
    data_model: str | None = None
    linear_num_value_heads: int = 16
    tie_embeddings: bool = True
    sliding_window: int = 0
    rotary_base_local: int = 0
    unembedded_token_ids: tuple[int, ...] = ()

    @property
    def layer_types(self) -> tuple[str, ...]:
        if self.family == "gemma":
            return tuple("full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(self.num_layers))
        return tuple("linear_attention" if self.hybrid and i % 4 != 3 else "full_attention"
                     for i in range(self.num_layers))

    @property
    def gdn_value_size(self) -> int:
        return self.linear_num_value_heads * 128

    @property
    def gdn_sections(self) -> tuple[int, ...]:
        """Fused GDN in_proj rows: Q, K (16 x 128 each), V, Z (value heads x 128), beta, alpha."""
        v = self.gdn_value_size
        return (2048, 2048, v, v, self.linear_num_value_heads, self.linear_num_value_heads)

    @property
    def gdn_feature_sections(self) -> tuple[int, ...]:
        q, k, v, z, beta, alpha = self.gdn_sections
        return (q + k + v, z, beta, alpha)

    def hidden_linear_shapes(self) -> dict[str, tuple[int, ...]]:
        """TE Linear/LayerNormLinear projection modules (name without .weight) with their weight shapes."""
        return {name.removesuffix(".weight"): shape for name, shape in self.parameter_shapes().items()
                if len(shape) == 2 and name.startswith("decoder.layers.")}

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.kv_channels

    @property
    def kv_size(self) -> int:
        return self.num_query_groups * self.kv_channels

    @property
    def parameters(self) -> int:
        """Unique trainable text parameters."""
        return sum(math.prod(shape) for shape in self.parameter_shapes().values())

    @property
    def hidden_matrix_count(self) -> int:
        return 4 * self.num_layers

    @property
    def qkv_split_shapes(self) -> tuple[int, ...]:
        """Muon splits each KV group into Q[, gate], K, V sections."""
        q = self.query_size // self.num_query_groups
        return (q, q, self.kv_channels, self.kv_channels) if self.hybrid else (
            q, self.kv_channels, self.kv_channels)

    def parameter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Complete parameter inventory under Megatron Core names."""
        h, f = self.hidden_size, self.ffn_hidden_size
        result = {"embedding.word_embeddings.weight": (self.vocab_size, h),
                  "decoder.final_layernorm.weight": (h,)}
        if not self.tie_embeddings:
            result["output_layer.weight"] = (self.vocab_size, h)
        for layer, kind in enumerate(self.layer_types):
            block = {"mlp.linear_fc1.weight": (2 * f, h),
                     "mlp.linear_fc1.layer_norm_weight": (h,),
                     "mlp.linear_fc2.weight": (h, f)}
            if kind == "linear_attention":
                v, heads = self.gdn_value_size, self.linear_num_value_heads
                block.update({"self_attention.in_proj.weight": (sum(self.gdn_sections), h),
                              "self_attention.in_proj.layer_norm_weight": (h,),
                              "self_attention.out_proj.weight": (h, v),
                              "self_attention.conv1d.weight": (4096 + v, 1, 4),
                              "self_attention.A_log": (heads,),
                              "self_attention.dt_bias": (heads,),
                              "self_attention.out_norm.weight": (128,)})
            else:
                block.update({"self_attention.linear_qkv.weight": (
                                  self.query_size * (2 if self.hybrid else 1) + 2 * self.kv_size, h),
                              "self_attention.linear_qkv.layer_norm_weight": (h,),
                              "self_attention.linear_proj.weight": (h, self.query_size)})
                if self.qk_layernorm:
                    block.update({"self_attention.q_layernorm.weight": (self.kv_channels,),
                                  "self_attention.k_layernorm.weight": (self.kv_channels,)})
            if self.family == "gemma":
                block.update({"self_attention.linear_proj.post_layernorm.weight": (h,),
                              "mlp.linear_fc2.post_layernorm.weight": (h,)})
            result.update({f"decoder.layers.{layer}.{name}": shape for name, shape in block.items()})
        return result

    def provider_settings(self) -> dict[str, Any]:
        settings = {
            "num_layers": self.num_layers, "hidden_size": self.hidden_size,
            "ffn_hidden_size": self.ffn_hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_query_groups": self.num_query_groups, "kv_channels": self.kv_channels,
            "vocab_size": self.vocab_size, "normalization": "RMSNorm",
            "layernorm_epsilon": self.layernorm_epsilon, "gated_linear_unit": True,
            "add_bias_linear": False, "add_qkv_bias": False, "qk_layernorm": self.qk_layernorm,
            "qk_l2_norm": False, "share_embeddings_and_output_weights": self.tie_embeddings,
            "transformer_impl": "transformer_engine", "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1, "context_parallel_size": 1,
            "sequence_parallel": False, "position_embedding_type": "rope",
            "rotary_base": self.rotary_base, "rotary_percent": .25 if self.hybrid else 1.,
            "rope_scaling": self.rope_scaling_factor is not None,
            "init_method_std": .02, "embedding_init_method_std": .02,
            "hidden_dropout": 0., "attention_dropout": 0., "mtp_num_layers": 0,
            "attention_output_gate": self.hybrid, "layernorm_zero_centered_gamma": self.hybrid,
        }
        if self.rope_scaling_factor is not None:
            settings["rope_scaling_factor"] = self.rope_scaling_factor
        if self.hybrid:
            settings.update(experimental_attention_variant="gated_delta_net",
                            linear_attention_freq=4,
                            linear_conv_kernel_dim=4, linear_key_head_dim=128,
                            linear_value_head_dim=128, linear_num_key_heads=16,
                            linear_num_value_heads=self.linear_num_value_heads, hetereogenous_dist_checkpoint=True)
        if self.family == "gemma":
            settings.update(rotary_base=(self.rotary_base_local, self.rotary_base), layernorm_zero_centered_gamma=True,
                            window_size=self.sliding_window, interleaved_attn_pattern=(5, 1),
                            softmax_scale=self.kv_channels ** -.5, rope_scaling_factor=1.)
        return settings


_SPECS = {
    "qwen3.5-0.8b": ModelSpec("qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B-Base",
        "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", 24, 1024, 3584, 8, 2, 256,
        248320, 248044, 262144, 10000000, True),
    "llama3.2-1b": ModelSpec("llama3.2-1b", "meta-llama/Llama-3.2-1B",
        "4e20de362430cd3b72f300e6b0f18e50e7166e08", 16, 2048, 8192, 32, 8, 64,
        128256, 128001, 131072, 500000, family="llama", qk_layernorm=False,
        layernorm_epsilon=1e-5, rope_scaling_factor=32.),
    "gemma3-1b": ModelSpec("gemma3-1b", "google/gemma-3-1b-pt",
        "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29", 26, 1152, 6912, 4, 1, 256,
        262144, 1, 32768, 1000000, family="gemma", sliding_window=512, rotary_base_local=10000,
        unembedded_token_ids=(262144,)),
}

TRAINING_MODELS = ("qwen3.5-0.8b", "llama3.2-1b", "gemma3-1b")
QWEN35_MODELS = ("qwen3.5-0.8b",)
PRECISIONS = ("bf16", "nvfp4", "mxfp8")


def get_spec(name: str) -> ModelSpec:
    try:
        return _SPECS[name]
    except (KeyError, TypeError):
        raise ValueError(f"unsupported model: {name!r}; choose {', '.join(_SPECS)}") from None


def data_spec(name: str) -> ModelSpec:
    spec = get_spec(name)
    return get_spec(spec.data_model) if spec.data_model else spec


def check_precision(precision: str) -> None:
    if precision not in PRECISIONS:
        raise ValueError("precision must be bf16, nvfp4 or mxfp8")


def check_bf16_last_layers(spec: ModelSpec, precision: str, layers: int) -> None:
    if type(layers) is not int or not 0 <= layers <= spec.num_layers // 2:
        raise ValueError("BF16 final layers must be an integer from 0 to half the model depth")
    if layers and precision != "nvfp4":
        raise ValueError("BF16 final layers apply to NVFP4 models only")


def bf16_layer_modules(spec: ModelSpec, layers: int) -> set:
    first = spec.num_layers - layers
    return {name for name in spec.hidden_linear_shapes() if int(name.split(".")[2]) >= first} if layers else set()


def bf16_modules(spec: ModelSpec, config: dict) -> set:
    return bf16_layer_modules(spec, config.get("nvfp4_bf16_last_layers", 0))


def build_provider(spec: ModelSpec, sequence_length: int, precision: str, bf16_last_layers: int = 0):
    """Build Megatron-Bridge model provider for a pinned model specification."""
    check_precision(precision)
    check_bf16_last_layers(spec, precision, bf16_last_layers)
    if type(sequence_length) is not int or not 0 < sequence_length <= spec.max_sequence_length:
        raise ValueError("sequence length is outside the pinned model contract")
    import torch
    from megatron.bridge.models.gpt_provider import GPTModelProvider
    from megatron.core.transformer.enums import AttnBackend

    settings = spec.provider_settings()
    if spec.hybrid:
        from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
            get_transformer_block_with_experimental_attention_variant_spec,
        )
        from megatron.core.ssm.gated_delta_net import common
        if not common.HAVE_FLA:
            raise RuntimeError("Qwen3.5 training requires flash-linear-attention kernels")
        settings["transformer_layer_spec"] = get_transformer_block_with_experimental_attention_variant_spec
    provider, activation = GPTModelProvider, torch.nn.functional.silu
    if spec.family == "gemma":
        from .gemma import GemmaModelProvider as provider
        activation = torch.nn.functional.gelu
    return provider(**settings, seq_length=sequence_length,
        hf_model_id=spec.hf_model_id, hf_model_revision=spec.hf_revision,
        should_pad_vocab=True, make_vocab_size_divisible_by=128,
        attention_backend=AttnBackend.fused, activation_func=activation,
        bias_activation_fusion=True, bias_dropout_fusion=True, masked_softmax_fusion=True,
        persist_layer_norm=True, apply_rope_fusion=True,
        cross_entropy_loss_fusion=True, cross_entropy_fusion_impl="te",
        deterministic_mode=False, gradient_accumulation_fusion=True,
        cuda_graph_impl="none", recompute_granularity=None, use_te_rng_tracker=False,
        bf16=True, fp16=False, params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
        fp4="e2m1" if precision == "nvfp4" else None,
        fp4_recipe="nvfp4", fp4_param=False, fp8="e4m3" if precision == "mxfp8" else None, fp8_param=False,
        **({"fp8_recipe": "mxfp8"} if precision == "mxfp8" else {}),
        first_last_layers_bf16=bf16_last_layers > 0, num_layers_at_start_in_bf16=0,
        num_layers_at_end_in_bf16=bf16_last_layers, qk_clip=False, log_max_attention_logit=False)


def validate_provider(provider: Any, spec: ModelSpec, precision: str) -> None:
    check_precision(precision)
    expected = {**spec.provider_settings(), "bf16": True, "fp16": False,
                "qk_clip": False, "fp4": "e2m1" if precision == "nvfp4" else None,
                **({"fp8": "e4m3", "fp8_recipe": "mxfp8", "fp8_param": False} if precision == "mxfp8" else {}),
                "fp4_param": False, "cross_entropy_fusion_impl": "te",
                "cross_entropy_loss_fusion": True}
    for name, value in expected.items():
        if getattr(provider, name, object()) != value:
            raise ValueError(f"model setting {name} differs from {spec.name}: expected {value!r}")


def bare_name(name: str) -> str:
    while name.startswith("module."):
        name = name[7:]
    return name


def hf_config(spec: ModelSpec):
    """Independent text-only Hugging Face config (never fetches remote files)."""
    common = dict(hidden_size=spec.hidden_size, intermediate_size=spec.ffn_hidden_size,
        num_hidden_layers=spec.num_layers, num_attention_heads=spec.num_attention_heads,
        num_key_value_heads=spec.num_query_groups, head_dim=spec.kv_channels,
        vocab_size=spec.vocab_size, rms_norm_eps=spec.layernorm_epsilon, hidden_act="silu",
        attention_bias=False, attention_dropout=0., tie_word_embeddings=spec.tie_embeddings,
        eos_token_id=spec.eos_token_id, use_cache=False,
        max_position_embeddings=spec.max_sequence_length, initializer_range=.02)
    if spec.family == "llama":
        from transformers import LlamaConfig
        return LlamaConfig(**common, mlp_bias=False, bos_token_id=128000,
            rope_parameters={"rope_type": "llama3", "rope_theta": float(spec.rotary_base),
                             "factor": spec.rope_scaling_factor, "low_freq_factor": 1.,
                             "high_freq_factor": 4., "original_max_position_embeddings": 8192})
    if spec.family == "gemma":
        from transformers import Gemma3TextConfig
        return Gemma3TextConfig(**{k: v for k, v in common.items() if k != "hidden_act"},
            hidden_activation="gelu_pytorch_tanh", pad_token_id=0, bos_token_id=2,
            query_pre_attn_scalar=spec.kv_channels, sliding_window=spec.sliding_window,
            layer_types=list(spec.layer_types), final_logit_softcapping=None, attn_logit_softcapping=None,
            rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": float(spec.rotary_base_local)},
                             "full_attention": {"rope_type": "default", "rope_theta": float(spec.rotary_base)}})
    from transformers import Qwen3_5TextConfig
    return Qwen3_5TextConfig(**common, layer_types=list(spec.layer_types),
        linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=spec.linear_num_value_heads,
        rope_parameters={"rope_type": "default", "rope_theta": spec.rotary_base,
                         "partial_rotary_factor": .25, "mrope_interleaved": True,
                         "mrope_section": [11, 11, 10]})


def map_native_to_hf(named_parameters: Iterable, spec: ModelSpec, *, gradients: bool = False) -> dict:
    """Clone Megatron Core parameters into the Hugging Face parameter layout."""
    import torch
    source = {}
    for raw_name, parameter in named_parameters:
        name = bare_name(raw_name)
        if name in source:
            raise ValueError(f"duplicate native parameter: {name}")
        source[name] = parameter
    expected = spec.parameter_shapes()
    embedding = source.get("embedding.word_embeddings.weight")
    if spec.tie_embeddings:
        output = source.pop("output_layer.weight", None)
        if output is not None and (embedding is None or output.data_ptr() != embedding.data_ptr()):
            raise ValueError("embedding and output head must be tied")
    elif embedding is not None and source.get("output_layer.weight") is not None and (
            source["output_layer.weight"].data_ptr() == embedding.data_ptr()):
        raise ValueError("untied model shares its embedding and output head")
    if set(source) != set(expected):
        raise ValueError(f"native inventory differs: missing={sorted(set(expected)-set(source))}, "
                         f"extra={sorted(set(source)-set(expected))}")
    for name, shape in expected.items():
        if tuple(source[name].shape) != shape:
            raise ValueError(f"native shape mismatch: {name}")

    def take(name):
        return source[name].detach().clone()

    target = {"model.embed_tokens.weight": take("embedding.word_embeddings.weight"),
              "model.norm.weight": take("decoder.final_layernorm.weight")}
    target["lm_head.weight"] = (target["model.embed_tokens.weight"] if spec.tie_embeddings
                                else take("output_layer.weight"))
    h, f = spec.hidden_size, spec.ffn_hidden_size
    for i, kind in enumerate(spec.layer_types):
        native, hf = f"decoder.layers.{i}.", f"model.layers.{i}."
        fc1 = take(native + "mlp.linear_fc1.weight")
        target[hf + "mlp.gate_proj.weight"], target[hf + "mlp.up_proj.weight"] = fc1.split(f)
        norms = ((("mlp.linear_fc1.layer_norm_weight", "pre_feedforward_layernorm.weight"),
                  ("self_attention.linear_proj.post_layernorm.weight", "post_attention_layernorm.weight"),
                  ("mlp.linear_fc2.post_layernorm.weight", "post_feedforward_layernorm.weight"))
                 if spec.family == "gemma" else
                 (("mlp.linear_fc1.layer_norm_weight", "post_attention_layernorm.weight"),))
        for old, new in (("mlp.linear_fc2.weight", "mlp.down_proj.weight"), *norms):
            target[hf + new] = take(native + old)
        if kind == "linear_attention":
            q, k, v, z, b, a = take(native + "self_attention.in_proj.weight").split(spec.gdn_sections)
            target[hf + "linear_attn.in_proj_qkv.weight"] = torch.cat((q, k, v))
            for label, tensor in (("z", z), ("b", b), ("a", a)):
                target[hf + f"linear_attn.in_proj_{label}.weight"] = tensor
            for old, new in (("out_proj.weight", "out_proj.weight"),
                             ("conv1d.weight", "conv1d.weight"),
                             ("A_log", "A_log"), ("dt_bias", "dt_bias")):
                target[hf + "linear_attn." + new] = take(native + "self_attention." + old)
            target[hf + "linear_attn.norm.weight"] = take(native + "self_attention.out_norm.weight") + (0 if gradients else 1)
            target[hf + "input_layernorm.weight"] = take(native + "self_attention.in_proj.layer_norm_weight")
        else:
            qkv = take(native + "self_attention.linear_qkv.weight").reshape(
                spec.num_query_groups, sum(spec.qkv_split_shapes), h)
            parts = qkv.split(spec.qkv_split_shapes, dim=1)
            if spec.hybrid:
                q, gate, k, v = parts
                q = q.reshape(spec.num_attention_heads, spec.kv_channels, h)
                gate = gate.reshape_as(q)
                target[hf + "self_attn.q_proj.weight"] = torch.stack((q, gate), dim=1).reshape(-1, h)
            else:
                q, k, v = parts
                target[hf + "self_attn.q_proj.weight"] = q.reshape(-1, h).contiguous()
            target[hf + "self_attn.k_proj.weight"] = k.reshape(-1, h).contiguous()
            target[hf + "self_attn.v_proj.weight"] = v.reshape(-1, h).contiguous()
            names = (("linear_qkv.layer_norm_weight", "input_layernorm.weight"),
                     ("linear_proj.weight", "self_attn.o_proj.weight"))
            if spec.qk_layernorm:
                names += (("q_layernorm.weight", "self_attn.q_norm.weight"),
                          ("k_layernorm.weight", "self_attn.k_norm.weight"))
            for old, new in names:
                target[hf + new] = take(native + "self_attention." + old)
    return target
