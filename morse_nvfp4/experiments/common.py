"""Shared helpers for static quantization studies and observational operand captures."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

from ..evidence import atomic_json
from ..quartet2_native import saved_forward_bf16

CAPTURE_MODULES = (
    "decoder.layers.0.self_attention.in_proj",
    "decoder.layers.0.self_attention.out_proj",
    "decoder.layers.11.self_attention.linear_qkv",
    "decoder.layers.11.self_attention.linear_proj",
    "decoder.layers.23.mlp.linear_fc1",
    "decoder.layers.23.mlp.linear_fc2",
)

_ROTATION_CONSTANTS = {}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_record(payload):
    return {
        "data": payload.data.detach().cpu().clone(),
        "scales": payload.scales.detach().cpu().clone(),
        "tensor_scale": payload.tensor_scale.detach().cpu().clone(),
        "original_shape": tuple(payload.original_shape),
        "padded_shape": tuple(payload.padded_shape),
    }


@contextmanager
def capture_operands(directory, *, anchor, names=CAPTURE_MODULES, rank=None):
    """Save one complete raw-dY / saved-forward-X / W tuple per selected module.

    Only rank 0 is observed. No sampling or random draws occur, and every return
    value comes directly from the original encoder so training tensors are unchanged.
    """
    import torch
    from ..quartet2 import Quartet2Adapter

    if type(anchor) is not int or anchor < 0:
        raise ValueError("anchor must be a nonnegative integer")
    if not names or len(set(names)) != len(names):
        raise ValueError("capture module names must be unique and nonempty")
    rank = int(os.environ.get("RANK", "0")) if rank is None else rank
    if type(rank) is not int or rank < 0:
        raise ValueError("rank must be nonnegative")
    directory = Path(directory)
    summary = {
        "schema_version": 1,
        "anchor": anchor,
        "rank": rank,
        "expected_modules": list(names),
        "captures": [],
        "scope": (
            "first rank-zero microbatch; raw BF16 dY and exact saved forward packed X/W; "
            "observational instrumentation, excluded from timing"
        ),
    }
    if rank != 0:
        yield summary
        return
    directory.mkdir(parents=True, exist_ok=False)
    original = Quartet2Adapter._encode
    pending, completed = {}, set()

    def encode(adapter, quantizer, tensor):
        result = original(adapter, quantizer, tensor)
        name, role = quantizer.name, quantizer.role
        if name not in names or name in completed:
            return result
        if role not in ("input", "weight", "grad_output"):
            return result
        record = pending.setdefault(
            name,
            {"schema_version": 1, "anchor": anchor, "rank": rank, "module": name, "ticket": result.ticket},
        )
        if result.ticket != record["ticket"] or role in record:
            raise RuntimeError("capture did not observe one matched linear call")
        if role == "grad_output":
            record[role] = tensor.detach().reshape(-1, tensor.shape[-1]).cpu().clone()
        else:
            if len(result.payloads) != 1:
                raise RuntimeError("forward capture requires one saved packed payload")
            record[role] = payload_record(result.payloads[0])
        if all(key in record for key in ("input", "weight", "grad_output")):
            path = directory / (name + ".pt")
            temporary = path.with_suffix(".pt.partial")
            torch.save(record, temporary)
            temporary.rename(path)
            summary["captures"].append({
                "module": name,
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
                "dy_shape": list(record["grad_output"].shape),
                "weight_shape": list(record["weight"]["original_shape"]),
                "input_shape": list(record["input"]["original_shape"]),
            })
            completed.add(name)
            del pending[name]
            atomic_json(directory / "manifest.json", {**summary, "complete": completed == set(names)})
            if completed == set(names):
                Quartet2Adapter._encode = original
        return result

    Quartet2Adapter._encode = encode
    try:
        yield summary
    finally:
        if Quartet2Adapter._encode is encode:
            Quartet2Adapter._encode = original
        summary["complete"] = completed == set(names)
        atomic_json(directory / "manifest.json", summary)


def load_manifest(path):
    """Validate and load a rank-0 operand capture manifest."""
    path = Path(path).resolve()
    if path.stat().st_size > 65536:
        raise ValueError("capture manifest must be small")
    record = json.loads(path.read_text())
    if (record.get("schema_version") != 1
            or record.get("rank") != 0
            or record.get("complete") is not True
            or len(record.get("captures", [])) != len(record.get("expected_modules", []))
            or {row["module"] for row in record["captures"]} != set(record["expected_modules"])):
        raise ValueError("capture manifest does not acknowledge every selected module")
    for row in record["captures"]:
        relative = Path(row["file"])
        actual = (path.parent / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts
                or not actual.is_relative_to(path.parent)
                or not actual.is_file() or actual.stat().st_size != row["bytes"]):
            raise ValueError("capture path/size differs from manifest")
    return path, record


def _rotation_constants(device):
    import torch
    from ..quartet2_backward import NATIVE_H128_ORDER
    if device not in _ROTATION_CONSTANTS:
        signs8 = torch.tensor(
            [[-1. if bin(a & k).count("1") % 2 else 1. for k in range(8)] for a in range(8)],
            device=device,
        )
        order = torch.tensor(NATIVE_H128_ORDER, device=device)
        _ROTATION_CONSTANTS[device] = (signs8, order)
    return _ROTATION_CONSTANTS[device]


def rotation_matrix(h):
    """128x128 FP32 matrix M such that the native-order rotated block equals block @ M.T."""
    if tuple(h.shape) != (16, 128):
        raise ValueError("rotation requires the shared 16x128 H rows")
    signs8, order = _rotation_constants(h.device)
    natural = (signs8[:, None, :, None] * h.float().reshape(16, 8, 16)[None]).reshape(128, 128)
    return natural.index_select(0, order)


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def sum2(value):
    import torch
    return float(torch.sum(value.double() * value.double()))


def operand_error(quantized, rotated):
    import torch
    energy = sum2(rotated)
    return {
        "relative_mse": sum2(quantized - rotated) / energy,
        "inner_product_bias": float(torch.sum(quantized.double() * rotated.double())) / energy - 1,
    }


def update_elements(model="qwen3.5-0.8b", tokens=32768, microbatches=16):
    """Backward-encoded padded elements per rank per update: dY twice, saved X and W once."""
    from ..models import get_spec
    pad = lambda n: (n + 127) // 128 * 128
    total = 0
    for name, shape in get_spec(model).parameter_shapes().items():
        if len(shape) == 2 and name.startswith("decoder.layers."):
            out, inp = map(pad, shape)
            total += microbatches * (2 * tokens * out + tokens * inp + out * inp)
    return total


__all__ = [
    "CAPTURE_MODULES",
    "capture_operands",
    "file_sha256",
    "load_manifest",
    "operand_error",
    "payload_record",
    "rotation_matrix",
    "saved_forward_bf16",
    "sum2",
    "sync",
    "update_elements",
]
