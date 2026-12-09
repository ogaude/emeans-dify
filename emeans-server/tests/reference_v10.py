"""The v1.0 cluster(), dedup_hybrid() and cluster_gpu(), copied unchanged as parity references.

The sidecar's own functions moved to emeans-core in v1.1; the parity tests compare them with
these. Only the algorithms are copied: shared types and helpers come from emeans_server. The GPU
function (with its VRAM estimate and assignment step) keeps torch and emeans_rocm imports inside
the functions, so the CPU suite still imports this module.
"""

import time

import numpy as np
from faiss.contrib.e_means import NumpyEmeans

from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD, ClusterResult
from emeans_server.core.dedup import TOL, _clip
from emeans_server.core.gpu import GpuMemoryBudgetExceeded, _run_then_release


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


ASSIGN_STEP = 4096


def cluster_vram_bytes(n: int, d: int, k: int) -> int:
    """Planned VRAM for cluster_gpu: an estimate, not an exact accounting of emeans-rocm.

    FP32 rows (4nd) and their BF16 quantized copy (2nd); FP32 and BF16 centroids plus the
    update accumulators (12kd); one FP32 score block of ASSIGN_STEP x k for training and one
    for the final assignment; the FP32 similarities and int64 labels (12n).
    """
    step = max(1, min(n, ASSIGN_STEP))
    return 6 * n * d + 12 * k * d + 2 * 4 * step * k + 12 * n


def cluster_gpu(
    x: np.ndarray,
    k: int,
    *,
    seed: int = 1234,
    nepochs: int = 5,
    unused_threshold: float = DEFAULT_UNUSED_THRESHOLD,
    vram_fraction: float = 0.5,
    device: str = "cuda",
) -> ClusterResult:
    """Spherical e-means on the GPU with the centered BF16 cast, FP32 final assignment.

    The plain BF16 default loses recall on unit vectors in a tight cone, so the cast is
    centered on the data mean. Labels and similarities come from an FP32 assignment against
    the final centroids, so the output matches the CPU path regardless of the quantizer.
    Like dedup_exact_gpu, it refuses up front (GpuMemoryBudgetExceeded) when the planned
    buffers exceed `vram_fraction` of the free VRAM.
    """
    n, d = x.shape
    if k >= n:
        raise ValueError("cluster_gpu needs k < n")
    import torch

    free = torch.cuda.mem_get_info()[0]
    if cluster_vram_bytes(n, d, k) > vram_fraction * free:
        raise GpuMemoryBudgetExceeded("planned GPU buffers exceed the VRAM budget")

    return _run_then_release(
        torch, _cluster_gpu_impl, x, k, seed, nepochs, unused_threshold, device
    )


def _cluster_gpu_impl(x, k, seed, nepochs, unused_threshold, device):
    import torch
    from emeans_rocm import QuantizedEmeans
    from emeans_rocm.quantizer import CastQuantizer

    n, d = x.shape
    xg = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    q = CastQuantizer(d, torch.bfloat16, center=True)
    q.train(xg[:100_000])
    q.to(xg.device)
    em = QuantizedEmeans(
        d,
        k,
        nepochs=nepochs,
        seed=seed,
        spherical=True,
        unused_threshold=unused_threshold,
        quantizer=q,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    em.train(xg)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    # Read the trained centroids from the model, as benchmarks/engines.py does, rather than
    # depending on the shape of train()'s return value.
    cent = torch.as_tensor(em.centroids)
    cent = cent.to(device=xg.device, dtype=torch.float32).contiguous()
    sims = torch.empty(n, dtype=torch.float32, device=xg.device)
    lab = torch.empty(n, dtype=torch.long, device=xg.device)
    step = max(1, min(n, ASSIGN_STEP))
    for b0 in range(0, n, step):
        s = xg[b0 : b0 + step] @ cent.T
        m, a = s.max(dim=1)
        sims[b0 : b0 + step] = m
        lab[b0 : b0 + step] = a
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    labels = lab.cpu().numpy().astype(np.int64)
    return ClusterResult(
        labels=labels,
        centroids=np.ascontiguousarray(cent.cpu().numpy(), dtype=np.float32),
        similarities=sims.cpu().numpy().astype(np.float32),
        sizes=np.bincount(labels, minlength=k).astype(np.int64),
        k=k,
        train_ms=(t1 - t0) * 1000,
        assign_ms=(t2 - t1) * 1000,
        trained=True,
    )
