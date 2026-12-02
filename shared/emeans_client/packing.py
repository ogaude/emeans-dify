"""Float32 little-endian base64 packing for the sidecar wire format (stdlib only)."""

from __future__ import annotations

import base64
import math
import sys
from array import array
from collections.abc import Sequence
from typing import NamedTuple


class PackedVectors(NamedTuple):
    data: str
    n: int
    dim: int

    def to_wire(self) -> dict:
        return {"dtype": "float32", "shape": [self.n, self.dim], "data": self.data}


def pack_f32(rows: Sequence[Sequence[float]]) -> PackedVectors:
    """Pack equal-length float rows into base64 little-endian float32."""
    if len(rows) == 0:
        raise ValueError("cannot pack zero vectors")
    dim = len(rows[0])
    if dim == 0:
        raise ValueError("vectors must have at least one dimension")
    buf = array("f")
    for i, row in enumerate(rows):
        if len(row) != dim:
            raise ValueError(f"ragged vectors: row {i} has {len(row)} values, expected {dim}")
        buf.extend(row)
        # array("f") silently turns a finite double above the float32 range into inf; refuse it
        # here so it is not reported later as a NaN/inf input. Real NaN/inf inputs pass through
        # unchanged and are rejected by the sidecar as before.
        if any(map(math.isinf, buf[-dim:])) and all(map(math.isfinite, row)):
            raise ValueError(f"row {i} has a value outside the float32 range")
    if sys.byteorder != "little":
        buf.byteswap()
    return PackedVectors(base64.b64encode(buf.tobytes()).decode("ascii"), len(rows), dim)
