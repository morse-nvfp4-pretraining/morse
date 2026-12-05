"""QUASAR weight fitting on Morse-4d forward payloads (1x16 rowwise groups only).

The backward re-encodes the forward payload, so only the rowwise forward weight payload is fitted.
For rowwise groups the factored saliency reduces to the input's lag-one EMA E[x_j^2] over 64 sampled
rows per microbatch. The incumbent is the Morse-4d forward payload and its tensor scale is kept.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from .quasar import FACTORS, recipe_options

RECIPE = "factored"


class QuasarFitter:
    def __init__(self, recipe=RECIPE):
        self.factors, self.refinements, self.shrinkage = recipe_options(recipe)
        self.recipe = recipe

    def settings(self):
        return {"recipe": self.recipe, "factors": list(self.factors), "refinements": self.refinements,
                "shrinkage": self.shrinkage, "orientation": "rowwise forward payload only",
                "saliency": "lag-one EMA (0.95) of E[x_j^2] from 64 sampled rows of the actual quantizer input per microbatch",
                "incumbent": "selected forward encoder payload; tensor scale kept", "kernel": "quasar fused Triton search"}

    @torch.no_grad()
    def encode(self, weight, incumbent, moments):
        from .quasar import _kernel
        rows, cols = weight.shape
        padded_rows, padded_cols = incumbent.padded_shape
        if (weight.dtype != torch.bfloat16 or not weight.is_contiguous() or rows % 8 or cols % 16
                or tuple(incumbent.original_shape) != (rows, cols) or moments is None
                or moments.dtype != torch.float32 or tuple(moments.shape) != (cols,)):
            raise ValueError("QUASAR fitting needs a contiguous BF16 weight, its forward payload and column moments")
        data, scales = incumbent.data.clone(), incumbent.scales.clone()
        amax = (incumbent.tensor_scale.reshape(1) * 2688.).contiguous()
        saliency = moments.reshape(1, cols).expand(rows, cols)
        _kernel()[(rows // 8, cols // 16)](
            weight, saliency, data, scales.view(torch.uint8), amax, padded_cols, *weight.stride(), *saliency.stride(),
            padded_cols // 16, True, tuple(6 / factor for factor in self.factors), len(self.factors),
            self.refinements, self.shrinkage, num_warps=4, enable_fp_fusion=False)
        return replace(incumbent, data=data, scales=scales)


__all__ = ["QuasarFitter", "FACTORS"]
