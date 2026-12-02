import base64
import binascii
from typing import Literal

import numpy as np
from pydantic import BaseModel

from emeans_server.errors import ApiError
from emeans_server.settings import Settings

_NORM_BLOCK_ELEMS = 1 << 20  # float64 elements normalised per block (8 MiB)


class VectorsIn(BaseModel):
    dtype: Literal["float32"]
    shape: tuple[int, int]
    data: str


def decode_vectors(v: VectorsIn, settings: Settings) -> np.ndarray:
    """Validate and decode a wire payload into unit-norm float32 rows.

    Checks run cheapest first so no allocation is proportional to a claimed shape
    until that shape is consistent with the data actually sent.
    """
    n, d = v.shape
    if n < 1 or d < 1:
        raise ApiError(422, "bad_shape", f"shape {[n, d]} must have both entries >= 1")
    if n > settings.max_vectors:
        raise ApiError(413, "too_many_vectors", f"n={n} exceeds max_vectors={settings.max_vectors}")
    if d > settings.max_dim:
        raise ApiError(413, "dim_too_large", f"d={d} exceeds max_dim={settings.max_dim}")
    nbytes = n * d * 4
    if nbytes > settings.max_body_bytes:
        raise ApiError(
            413,
            "payload_too_large",
            f"shape {[n, d]} needs {nbytes} bytes, above max_body_bytes={settings.max_body_bytes}",
        )
    expected_chars = 4 * ((nbytes + 2) // 3)
    if len(v.data) != expected_chars:
        raise ApiError(
            422,
            "length_mismatch",
            f"vectors.data has {len(v.data)} base64 characters but shape {[n, d]} needs "
            f"{expected_chars}",
        )
    try:
        raw = base64.b64decode(v.data, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(422, "bad_base64", "vectors.data is not valid base64") from None
    if len(raw) != nbytes:
        raise ApiError(
            422,
            "length_mismatch",
            f"vectors.data holds {len(raw)} bytes but shape {[n, d]} needs {nbytes}",
        )
    x = np.frombuffer(raw, dtype="<f4").reshape(n, d)
    finite = np.isfinite(x).all(axis=1)
    if not finite.all():
        i = int(np.argmin(finite))
        raise ApiError(422, "nan_or_inf", f"row {i} contains NaN or inf", index=i)
    # Norms and division run in float64, in row blocks: squaring finite float32 values in
    # float64 can neither overflow (|x| <= 3.4e38) nor underflow to 0 (|x| >= 1.4e-45),
    # so a row is zero_norm only when it is all zeros and every output row is unit-norm.
    # Blocking keeps the float64 copy small instead of doubling peak memory.
    out = np.empty((n, d), dtype=np.float32)
    step = max(1, _NORM_BLOCK_ELEMS // d)
    for a in range(0, n, step):
        blk = x[a : a + step].astype(np.float64)
        norms = np.linalg.norm(blk, axis=1, keepdims=True)
        zero = norms[:, 0] == 0
        if zero.any():
            i = a + int(np.argmax(zero))
            raise ApiError(422, "zero_norm", f"row {i} has zero norm", index=i)
        out[a : a + step] = blk / norms
    return out
