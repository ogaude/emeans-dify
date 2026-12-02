"""Embedding in byte-aware batches so no daemon message approaches its 5 MB line cap."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

EmbedFn = Callable[[list[str]], list[list[float]]]

# Estimated JSON bytes per float in an embedding response. The measured value on the real invoke
# path was 13.3 B/float (TEI float32); 23 keeps a wide margin for providers that return
# float64 reprs.
DEFAULT_BYTES_PER_FLOAT = 23.0
DEFAULT_BYTE_BUDGET = 1_500_000
PLUGIN_TIME_LIMIT_S = 600


class EmbeddingError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def batch_size_for(
    dim: int,
    *,
    max_batch: int = 32,
    byte_budget: int = DEFAULT_BYTE_BUDGET,
    bytes_per_float: float = DEFAULT_BYTES_PER_FLOAT,
) -> int:
    return max(1, min(max_batch, int(byte_budget // (dim * bytes_per_float))))


def embed_all(
    texts: list[str],
    embed_fn: EmbedFn,
    *,
    max_batch: int = 32,
    probe: int = 8,
    byte_budget: int = DEFAULT_BYTE_BUDGET,
    bytes_per_float: float = DEFAULT_BYTES_PER_FLOAT,
    time_budget_s: float = 480.0,
    clock: Callable[[], float] = time.monotonic,
) -> list[list[float]]:
    if not texts:
        return []

    def call(batch: list[str]) -> list[list[float]]:
        try:
            got = embed_fn(batch)
        except EmbeddingError:
            raise
        except Exception as e:  # noqa: BLE001 - provider errors are re-templated and truncated
            raise EmbeddingError(
                f"Embedding model call failed ({type(e).__name__}): {str(e)[:200]}"
            ) from None
        if len(got) != len(batch):
            raise EmbeddingError(
                f"Embedding model returned {len(got)} vectors for {len(batch)} texts"
            )
        return got

    t0 = clock()
    rows: list[list[float]] = []
    probe_n = max(1, min(probe, max_batch, len(texts)))
    rows.extend(call(texts[:probe_n]))
    dim = len(rows[0])
    if dim == 0 or any(len(r) != dim for r in rows):
        raise EmbeddingError("Embedding model returned vectors of differing dimensions")
    size = batch_size_for(
        dim, max_batch=max_batch, byte_budget=byte_budget, bytes_per_float=bytes_per_float
    )
    pos = probe_n
    checked = False
    while pos < len(texts):
        batch = texts[pos : pos + size]
        b0 = clock()
        got = call(batch)
        b1 = clock()
        if any(len(r) != dim for r in got):
            raise EmbeddingError("Embedding model returned vectors of differing dimensions")
        rows.extend(got)
        pos += len(batch)
        if not checked and len(batch) == size:
            checked = True
            remaining_batches = math.ceil((len(texts) - pos) / size)
            projected = (b1 - t0) + (b1 - b0) * remaining_batches
            if remaining_batches and projected > time_budget_s:
                raise BudgetExceeded(
                    f"About {int(projected)} s needed for {len(texts)} chunks; the plugin time "
                    f"limit is about {PLUGIN_TIME_LIMIT_S} s. Lower max_chunks or split the "
                    "document."
                )
    return rows
