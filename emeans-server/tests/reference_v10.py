"""The v1.0 CPU cluster() and dedup_hybrid(), copied unchanged as parity references.

The sidecar's own functions moved to emeans-core in v1.1; the parity tests compare them with
these. Only the two algorithms are copied: shared types and helpers come from emeans_server.
"""

import time

import numpy as np
from faiss.contrib.e_means import NumpyEmeans

from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD, ClusterResult
from emeans_server.core.dedup import TOL, _clip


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


def dedup_hybrid(
    x: np.ndarray,
    threshold: float,
    labels: np.ndarray,
    centroids: np.ndarray,
    neighbor_clusters: int,
    block: int = 1024,
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """Leader-rule dedup that compares each row only with kept rows in nearby clusters.

    Each row is compared with earlier kept rows in its own cluster (``labels``) and in the
    ``neighbor_clusters`` other clusters whose centroids are most similar to that row. Every
    drop decision is an FP32 dot product against an earlier kept row, at least
    ``threshold - TOL``. Only earlier kept rows can drop a row, so this never drops a row that
    is not a duplicate. It can miss a drop and keep a near-duplicate that exact would drop;
    that extra kept row may then drop a later row that exact keeps, so the kept set can differ
    from exact (a different representative), not only grow.
    """
    n, _ = x.shape
    if n == 0:
        return [], {}
    block = max(1, int(block))
    k = len(centroids)
    m = max(0, int(neighbor_clusters))
    probes = min(m + 1, k)
    cut = threshold - TOL
    per_cluster: list[list[int]] = [[] for _ in range(k)]
    kept: list[int] = []
    dropped: dict[int, tuple[int, float]] = {}
    for b0 in range(0, n, block):
        blk = x[b0 : b0 + block]
        own = labels[b0 : b0 + block]
        if probes < k:
            sc = blk @ centroids.T
            sc[np.arange(len(blk)), own] = np.inf
            top = np.argpartition(-sc, probes - 1, axis=1)[:, :probes]
        else:
            top = np.broadcast_to(np.arange(k), (len(blk), k))
        for r in range(len(blk)):
            j = b0 + r
            parts = [per_cluster[c] for c in top[r] if per_cluster[c]]
            if parts:
                cand = np.sort(np.fromiter((i for p in parts for i in p), np.int64))
                sims = x[cand] @ x[j]
                a = int(sims.argmax())
                best = float(sims[a])
                if best >= cut:
                    dropped[j] = (int(cand[a]), _clip(best))
                    continue
            kept.append(j)
            per_cluster[int(own[r])].append(j)
    return kept, dropped
