"""Hash canonical state values without converting tensor dtypes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from struct import pack

import numpy as np


@dataclass(frozen=True)
class TensorBytes:
    dtype: str
    shape: tuple[int, ...]
    data: bytes


def fingerprint(state) -> str:
    digest = hashlib.sha256()

    def field(value: bytes) -> None:
        digest.update(pack(">Q", len(value)))
        digest.update(value)

    def visit(value) -> None:
        if isinstance(value, TensorBytes):
            field(b"tensor-bytes")
            field(value.dtype.encode("ascii"))
            field(json.dumps(value.shape).encode("ascii"))
            field(value.data)
        elif isinstance(value, np.ndarray):
            field(b"array")
            field(value.dtype.str.encode("ascii"))
            field(json.dumps(value.shape).encode("ascii"))
            field(value.tobytes(order="C"))
        elif isinstance(value, dict):
            field(b"mapping")
            field(pack(">Q", len(value)))
            for key in sorted(value):
                visit(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            field(b"tuple" if isinstance(value, tuple) else b"list")
            field(pack(">Q", len(value)))
            for item in value:
                visit(item)
        else:
            field(b"scalar")
            field(json.dumps(value, allow_nan=False).encode("utf-8"))

    visit(state)
    return digest.hexdigest()
