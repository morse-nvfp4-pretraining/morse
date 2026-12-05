"""Deterministic little-endian int32 token window loader with exact cursor resume.

Each sequence consumes ``sequence_length + 1`` tokens (inputs + shifted next-token labels).
Complete global batches are read once in deterministic order without shuffling, wrapping, or padding.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def _integer(name: str, value: int, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class TokenBatch:
    tokens: torch.Tensor
    labels: torch.Tensor
    sequence_ids: tuple[int, ...]
    token_offsets: tuple[int, ...]
    content_sha256: str


class TokenWindowLoader:
    """Read identical global windows across runs and disjoint slices across data-parallel ranks."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        sequence_length: int,
        micro_batch_size: int,
        global_batch_size: int,
        vocab_size: int,
        data_parallel_size: int = 1,
        data_parallel_rank: int = 0,
        start_token: int = 0,
    ) -> None:
        self.sequence_length = _integer("sequence_length", sequence_length, minimum=1)
        self.micro_batch_size = _integer("micro_batch_size", micro_batch_size, minimum=1)
        self.global_batch_size = _integer("global_batch_size", global_batch_size, minimum=1)
        self.vocab_size = _integer("vocab_size", vocab_size, minimum=1)
        self.data_parallel_size = _integer("data_parallel_size", data_parallel_size, minimum=1)
        self.data_parallel_rank = _integer("data_parallel_rank", data_parallel_rank)
        self.start_token = _integer("start_token", start_token)
        if self.data_parallel_rank >= self.data_parallel_size:
            raise ValueError("data_parallel_rank must be less than data_parallel_size")
        local_wave = self.micro_batch_size * self.data_parallel_size
        if self.global_batch_size % local_wave:
            raise ValueError("global_batch_size must be divisible by micro_batch_size * data_parallel_size")
        self.accumulation_steps = self.global_batch_size // local_wave
        self.path = Path(path)
        self._stream = self.path.open("rb")
        try:
            self.file_bytes = os.fstat(self._stream.fileno()).st_size
            if self.file_bytes % 4:
                raise ValueError("token file byte size must be divisible by 4 (int32 payload)")
            self.token_count = self.file_bytes // 4
            if self.start_token > self.token_count:
                raise ValueError("start_token exceeds token file length")
            tokens_per_step = self.global_batch_size * (self.sequence_length + 1)
            self.available_steps = (self.token_count - self.start_token) // tokens_per_step
            if self.available_steps == 0:
                raise ValueError("token file does not contain one complete global step")
        except BaseException:
            self._stream.close()
            raise
        self._cursor = 0
        self._ahead: dict[int, bytes] = {}

    def require_steps(self, num_steps: int) -> None:
        _integer("num_steps", num_steps, minimum=1)
        if num_steps > self.available_steps:
            raise ValueError(f"requested {num_steps} steps, but only {self.available_steps} complete steps fit")

    def batch(self, step: int, microbatch: int = 0, *, raw: bytes | None = None) -> TokenBatch:
        _integer("step", step)
        _integer("microbatch", microbatch)
        if step >= self.available_steps:
            raise IndexError("step exceeds complete token panel capacity; epoch wrapping is disabled")
        if microbatch >= self.accumulation_steps:
            raise IndexError("microbatch exceeds accumulation_steps")
        first_sequence = (
            (step * self.accumulation_steps + microbatch) * self.data_parallel_size
            + self.data_parallel_rank
        ) * self.micro_batch_size
        sequence_ids = tuple(range(first_sequence, first_sequence + self.micro_batch_size))
        stride = self.sequence_length + 1
        offsets = tuple(self.start_token + index * stride for index in sequence_ids)
        byte_count = self.micro_batch_size * stride * 4
        if self._stream.closed:
            raise ValueError("token loader is closed")
        if raw is None:
            if os.fstat(self._stream.fileno()).st_size != self.file_bytes:
                raise ValueError("token file size changed after loader initialization")
            self._stream.seek(offsets[0] * 4)
            raw = self._stream.read(byte_count)
        if len(raw) != byte_count:
            raise ValueError("token file returned a truncated microbatch")
        digest = hashlib.sha256(raw).hexdigest()

        import torch

        payload = bytearray(raw)
        if sys.byteorder != "little":
            import array

            native = array.array("i")
            if native.itemsize != 4:
                raise RuntimeError("this host does not provide a 32-bit array integer")
            native.frombytes(payload)
            native.byteswap()
            payload = bytearray(native.tobytes())
        windows = torch.frombuffer(payload, dtype=torch.int32).to(dtype=torch.int64).reshape(
            self.micro_batch_size, stride
        )
        low, high = int(windows.min().item()), int(windows.max().item())
        if low < 0 or high >= self.vocab_size:
            raise ValueError(f"token IDs outside [0, {self.vocab_size}): min={low}, max={high}")
        return TokenBatch(
            tokens=windows[:, :-1].contiguous(),
            labels=windows[:, 1:].contiguous(),
            sequence_ids=sequence_ids,
            token_offsets=offsets,
            content_sha256=digest,
        )

    def next_batch(self) -> TokenBatch:
        step, microbatch = divmod(self._cursor, self.accumulation_steps)
        result = self.batch(step, microbatch, raw=self._ahead.pop(self._cursor, None))
        self._cursor += 1
        return result

    def read_ahead(self, steps: int) -> None:
        _integer("steps", steps, minimum=1)
        if self._stream.closed:
            raise ValueError("token loader is closed")
        if os.fstat(self._stream.fileno()).st_size != self.file_bytes:
            raise ValueError("token file size changed after loader initialization")
        stride, wave = self.sequence_length + 1, self.micro_batch_size * self.data_parallel_size
        byte_count = self.micro_batch_size * stride * 4
        last = min(self._cursor + steps * self.accumulation_steps, self.available_steps * self.accumulation_steps)
        for cursor in range(self._cursor, last):
            if cursor not in self._ahead:
                first_sequence = cursor * wave + self.data_parallel_rank * self.micro_batch_size
                self._stream.seek((self.start_token + first_sequence * stride) * 4)
                self._ahead[cursor] = self._stream.read(byte_count)

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "sequence_length": self.sequence_length,
            "micro_batch_size": self.micro_batch_size,
            "global_batch_size": self.global_batch_size,
            "vocab_size": self.vocab_size,
            "data_parallel_size": self.data_parallel_size,
            "data_parallel_rank": self.data_parallel_rank,
            "start_token": self.start_token,
            "file_bytes": self.file_bytes,
            "consumed_microbatches": self._cursor,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected = self.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("token cursor state has an unsupported schema")
        for key, value in expected.items():
            if key != "consumed_microbatches" and (
                type(state[key]) is not int or state[key] != value
            ):
                raise ValueError(f"token cursor state differs in {key}")
        cursor = _integer("consumed_microbatches", state["consumed_microbatches"])
        if cursor > self.available_steps * self.accumulation_steps:
            raise ValueError("token cursor exceeds complete token panel capacity")
        self._cursor = cursor
        self._ahead.clear()

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> TokenWindowLoader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
