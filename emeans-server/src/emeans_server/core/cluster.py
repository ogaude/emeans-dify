import time
from dataclasses import dataclass

import numpy as np
from faiss.contrib.e_means import NumpyEmeans

# e-means cluster revival: clusters below this fraction of the mean mass are re-seeded. Passed
# explicitly to NumpyEmeans (its own `None` default means 0.1, or 0 when d <= 2). Shared by
# /cluster (as the request default) and /diversify.
DEFAULT_UNUSED_THRESHOLD = 0.1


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
    """Cluster unit-norm rows with e-means (spherical, cosine). Labels come from assign."""
    n, d = x.shape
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
        )
    em = NumpyEmeans(
        d,
        k,
        nepochs=nepochs,
        seed=seed,
        spherical=True,
        unused_threshold=unused_threshold,
    )
    t0 = time.perf_counter()
    em.train(x)
    t1 = time.perf_counter()
    similarities, labels = em.assign(x)
    t2 = time.perf_counter()
    labels = np.asarray(labels, dtype=np.int64)
    return ClusterResult(
        labels=labels,
        centroids=np.ascontiguousarray(em.centroids, dtype=np.float32),
        similarities=np.asarray(similarities, dtype=np.float32),
        sizes=np.bincount(labels, minlength=k).astype(np.int64),
        k=k,
        train_ms=(t1 - t0) * 1000,
        assign_ms=(t2 - t1) * 1000,
    )
