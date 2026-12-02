"""Seeded synthetic unit-norm cone mixture used as benchmark data.

Rows share one global direction (so pairwise cosines are not near zero, like real embeddings),
sit in a few hundred component cones, and carry per-row noise. The same arguments always give
the same bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

GENERATOR_VERSION = "mix-v1"
COMPONENTS = 256
# a: cosine of component directions to the shared direction (component-to-component cosine ~ a).
# b: cosine of a row to its component direction. Mean pairwise cosine is about a * b = 0.42.
A = 0.6
B = 0.7
CACHE_DIR = Path(__file__).parent / ".cache" / "data"


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def make_mixture(
    n: int,
    d: int = 768,
    seed: int = 0,
    components: int = COMPONENTS,
    a: float = A,
    b: float = B,
    chunk: int = 65536,
) -> np.ndarray:
    """Return an (n, d) float32 array of unit-norm rows, deterministic in (n, d, seed)."""
    rng = np.random.default_rng(seed)
    mu = _unit(rng.normal(size=(1, d)))
    z = _unit(rng.normal(size=(components, d)))
    comp_dirs = _unit(np.sqrt(a) * mu + np.sqrt(1.0 - a) * z)
    weights = rng.dirichlet(np.ones(components))
    out = np.empty((n, d), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        m = stop - start
        comp = rng.choice(components, size=m, p=weights)
        noise = _unit(rng.normal(size=(m, d)))
        rows = _unit(np.sqrt(b) * comp_dirs[comp] + np.sqrt(1.0 - b) * noise)
        out[start:stop] = rows.astype(np.float32)
    return out


def params(components: int = COMPONENTS, a: float = A, b: float = B) -> dict:
    return {
        "generator": GENERATOR_VERSION,
        "components": components,
        "a": a,
        "b": b,
        "weights": "dirichlet(1)",
    }


def cached(n: int, d: int = 768, seed: int = 0) -> np.ndarray:
    """Memory-mapped cached copy of make_mixture, generated once."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{GENERATOR_VERSION}-n{n}-d{d}-s{seed}.npy"
    if not path.exists():
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, make_mixture(n, d, seed))
        tmp.replace(path)
    return np.load(path, mmap_mode="r")


def load_dataset(name: str, n: int, d: int, seed: int) -> np.ndarray:
    if name == "synthetic":
        return cached(n, d, seed)
    if name == "realset":
        import realset

        return realset.load_embeddings(n, d, seed)
    raise ValueError(f"unknown dataset: {name}")
