import importlib.metadata
import time
from dataclasses import dataclass

import emeans_core
import numpy as np

# e-means cluster revival: clusters below this fraction of the mean mass are re-seeded. Passed
# explicitly to emeans-core (its own `None` default means 0.1, or 0 when d <= 2). Shared by
# /cluster (as the request default) and /diversify.
DEFAULT_UNUSED_THRESHOLD = 0.1


def _cpu_engine_label() -> str:
    """The CPU path's only engine, in emeans-core's own label format. Built from the installed
    faiss-cpu version so a CPU fit never runs emeans-core's backend probing."""
    try:
        version = importlib.metadata.version("faiss-cpu")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return f"faiss-cpu {version or '?'} NumpyEmeans"


@dataclass
class ClusterResult:
    labels: np.ndarray
    centroids: np.ndarray
    similarities: np.ndarray
    sizes: np.ndarray
    k: int
    train_ms: float = 0.0
    assign_ms: float = 0.0
    trained: bool = True  # False when k == n (one row per cluster, no e-means training)
    # emeans-core's reported engine label ("none" when no e-means training ran). On the CPU path a
    # fit that reports none falls back to the CPU path's only engine (faiss-cpu NumpyEmeans, the
    # same format as emeans-core). On the GPU path it is emeans-core's label, or null if
    # emeans-core omits it or reports it empty.
    engine: str | None = None
    # Set by the GPU path only: the quantizer that ran.
    quantizer: str | None = None


def resolve_k(n: int, k: int | None, target_cluster_size: int | None) -> int:
    """Pick the cluster count from exactly one of k or target_cluster_size, clamped to [1, n]."""
    if (k is None) == (target_cluster_size is None):
        raise ValueError("provide exactly one of k or target_cluster_size")
    if k is None:
        k = -(-n // max(1, target_cluster_size))
    return max(1, min(int(k), n))


def cluster(
    x: np.ndarray,
    k: int,
    *,
    seed: int = 1234,
    nepochs: int = 5,
    unused_threshold: float = DEFAULT_UNUSED_THRESHOLD,
) -> ClusterResult:
    """Cluster unit-norm rows with e-means (spherical, cosine) on the CPU, through emeans-core.

    Labels and similarities come from an FP32 assignment to the final centroids. ``init`` and
    ``nepochs`` are always passed: emeans-core's own defaults would change results.
    """
    n = x.shape[0]
    k = max(1, min(int(k), n))
    if k == n:
        # One row per cluster. Upstream e-means cluster revival does not always return a
        # permutation when n == k (some clusters empty, rows sharing a label), so skip training.
        t0 = time.perf_counter()
        centroids = np.ascontiguousarray(x, dtype=np.float32)
        similarities = np.einsum("ij,ij->i", centroids, centroids).astype(np.float32)
        return ClusterResult(
            labels=np.arange(n, dtype=np.int64),
            centroids=centroids.copy(),
            similarities=similarities,
            sizes=np.ones(n, dtype=np.int64),
            k=k,
            assign_ms=(time.perf_counter() - t0) * 1000,
            trained=False,
            engine="none",
        )
    out = emeans_core.fit(
        x,
        k,
        spherical=True,
        device="cpu",
        init="sample",
        nepochs=nepochs,
        seed=seed,
        unused_threshold=unused_threshold,
    )
    labels = np.asarray(out.labels, dtype=np.int64)
    return ClusterResult(
        labels=labels,
        centroids=np.ascontiguousarray(out.centroids, dtype=np.float32),
        similarities=np.asarray(out.scores, dtype=np.float32),
        sizes=np.bincount(labels, minlength=k).astype(np.int64),
        k=k,
        train_ms=out.info["train_ns"] / 1e6,
        assign_ms=out.info["assign_ns"] / 1e6,
        engine=out.info.get("engine") or _cpu_engine_label(),
    )
