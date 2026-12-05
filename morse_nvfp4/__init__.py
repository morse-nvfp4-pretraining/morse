"""Morse: Full NVFP4 Pretraining with Near-Optimal Unbiased Gradients."""
from __future__ import annotations

from . import morse, nn
from .morse import (
    ALGORITHM_ID,
    BLOCK,
    CONSTANTS,
    GROUP,
    OFFSETS_4D,
    RULES,
    encode,
    forward,
    haar,
    morse_runtime,
    quantize,
    quantize_gradient,
    quantize_saved,
    requantize,
    rotate,
    rotations,
)
from .nn import (
    MorseLinear,
    encode_morse_forward,
    morse_linear,
    patch_linear,
    patch_transformer_engine,
)

__version__ = "0.1.0"

__all__ = [
    "ALGORITHM_ID",
    "BLOCK",
    "CONSTANTS",
    "GROUP",
    "MorseLinear",
    "OFFSETS_4D",
    "RULES",
    "__version__",
    "encode",
    "encode_morse_forward",
    "forward",
    "haar",
    "morse",
    "morse_linear",
    "morse_runtime",
    "nn",
    "patch_linear",
    "patch_transformer_engine",
    "quantize",
    "quantize_gradient",
    "quantize_saved",
    "requantize",
    "rotate",
    "rotations",
]
