"""One spherical assignment scorer shared by every engine.

Inertia is sum over rows of (1 - max cosine to a unit-normalised centroid), computed in FP32
matmul blocks with float64 accumulation, so engines are compared on identical terms.
"""

from __future__ import annotations

import numpy as np


def _unit_centroids(centroids: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def spherical_inertia(x: np.ndarray, centroids: np.ndarray, block: int = 8192) -> float:
    c = _unit_centroids(centroids)
    total = 0.0
    for start in range(0, len(x), block):
        xb = np.ascontiguousarray(x[start : start + block], dtype=np.float32)
        best = (xb @ c.T).max(axis=1)
        total += float(np.sum(1.0 - best.astype(np.float64)))
    return total


def assign_labels(x: np.ndarray, centroids: np.ndarray, block: int = 8192) -> np.ndarray:
    c = _unit_centroids(centroids)
    labels = np.empty(len(x), dtype=np.int64)
    for start in range(0, len(x), block):
        xb = np.ascontiguousarray(x[start : start + block], dtype=np.float32)
        labels[start : start + block] = (xb @ c.T).argmax(axis=1)
    return labels
