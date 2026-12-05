"""In-place Transformer Engine cross-entropy logits overwrite for lower peak memory."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import hashlib
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path

_ACTIVE_OVERWRITE = None


class CrossEntropyOverwrite:
    def __init__(self):
        self.calls = 0
        self.max_reused_bytes = 0
        self._originals = []
        self._source_sha256 = {}
        self._native_signature = None

    def __enter__(self):
        global _ACTIVE_OVERWRITE
        if _ACTIVE_OVERWRITE is not None:
            raise RuntimeError("CE overwrite runtime is already active")
        extension = import_module("megatron.core.extensions.transformer_engine")
        language_module = import_module(
            "megatron.core.models.common.language_module.language_module"
        )
        te_cross_entropy = import_module("transformer_engine.pytorch.cross_entropy")
        original = getattr(extension, "te_parallel_cross_entropy", None)
        if not callable(original):
            raise RuntimeError("Megatron Core TE cross entropy is unavailable")
        if getattr(language_module, "te_parallel_cross_entropy", None) is not original:
            raise RuntimeError("LanguageModule TE cross entropy alias differs from Core")
        native = getattr(te_cross_entropy, "parallel_cross_entropy", None)
        if not callable(native):
            raise RuntimeError("Transformer Engine parallel_cross_entropy is unavailable")
        native_signature = signature(native)
        overwrite = native_signature.parameters.get("overwrite_input")
        if overwrite is None or overwrite.kind not in (
            Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY
        ):
            raise RuntimeError("Transformer Engine CE lacks overwrite_input support")
        has_graph_flag = "is_cg_capturable" in native_signature.parameters
        kwargs = {"overwrite_input": True}
        if has_graph_flag:
            kwargs["is_cg_capturable"] = False
        native_signature.bind(None, None, 0.0, False, None, -100, **kwargs)
        self._native_signature = str(native_signature)
        source_modules = [extension, language_module, te_cross_entropy]
        triton_module = getattr(te_cross_entropy, "triton_cross_entropy", None)
        if triton_module is not None:
            source_modules.append(triton_module)
        for module in source_modules:
            source_file = getattr(module, "__file__", None)
            if source_file is not None:
                self._source_sha256[module.__name__] = hashlib.sha256(
                    Path(source_file).read_bytes()
                ).hexdigest()

        @wraps(original)
        def reuse_logits(logits, labels, tp_group, is_cg_capturable=False):
            if getattr(logits, "ndim", None) != 3 or not logits.is_contiguous():
                raise ValueError("CE overwrite requires contiguous 3D logits")
            if is_cg_capturable and not has_graph_flag:
                raise RuntimeError("Transformer Engine CE lacks CUDA graph API")
            call_kwargs = {"overwrite_input": True}
            if has_graph_flag:
                call_kwargs["is_cg_capturable"] = is_cg_capturable
            loss = native(logits, labels, 0.0, False, tp_group, -100, **call_kwargs)
            self.calls += 1
            self.max_reused_bytes = max(self.max_reused_bytes, logits.numel() * logits.element_size())
            return loss

        self._originals = [
            (extension, "te_parallel_cross_entropy", original),
            (language_module, "te_parallel_cross_entropy", original),
        ]
        try:
            for module, name, _ in self._originals:
                setattr(module, name, reuse_logits)
        except BaseException:
            self._restore()
            raise
        _ACTIVE_OVERWRITE = self
        return self

    def _restore(self):
        for module, name, original in reversed(self._originals):
            setattr(module, name, original)
        self._originals = []

    def __exit__(self, exc_type, exc, traceback):
        global _ACTIVE_OVERWRITE
        try:
            self._restore()
        finally:
            if _ACTIVE_OVERWRITE is self:
                _ACTIVE_OVERWRITE = None
        return False

    def evidence(self):
        return {
            "mode": "ce_overwrite",
            "kernel": "transformer_engine_parallel_cross_entropy",
            "overwrite_input": True,
            "calls": self.calls,
            "max_reused_bytes": self.max_reused_bytes,
            "native_api_signature": self._native_signature,
            "source_sha256": self._source_sha256.copy(),
        }


@contextmanager
def throughput_loss_runtime(mode="stock"):
    if mode == "stock":
        yield None
    elif mode == "ce_overwrite":
        with CrossEntropyOverwrite() as adapter:
            yield adapter
    else:
        raise ValueError("throughput loss mode must be stock or ce_overwrite")
