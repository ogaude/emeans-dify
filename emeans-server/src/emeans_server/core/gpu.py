"""GPU exact dedup, and GPU clustering through emeans-core.

torch is imported inside the functions only, so the CPU path never loads it. Clustering runs in
emeans-core (which drives emeans-rocm); this module only maps its result and releases the VRAM.
"""

import logging
import traceback

import emeans_core
import numpy as np

from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD, ClusterResult
from emeans_server.core.dedup import TOL, _clip

log = logging.getLogger("emeans_server")


class GpuMemoryBudgetExceeded(RuntimeError):
    """The planned GPU buffers do not fit in the configured share of free VRAM."""


def is_gpu_oom(exc: BaseException) -> bool:
    """True for torch's out-of-memory error, checked by class name so torch is not imported."""
    return any(c.__name__ == "OutOfMemoryError" for c in type(exc).__mro__)


# Device-side workspace the buffer list below does not see: the BLAS handle and its matmul
# workspace, the torch context's first allocations. Measured at about 84 MB on the smallest
# inputs of benchmarks/results/gpu_dedup.jsonl.
GPU_WORKSPACE_BYTES = 96 << 20


def dedup_vram_bytes(n: int, d: int, block: int) -> int:
    """Planned VRAM for dedup_exact_gpu, with a margin for what is not preallocated.

    The preallocated FP32 buffers: the rows and the kept matrix (2 x 4nd), the block x n score
    buffer and the block x block Gram buffer. Not preallocated: the `blk[rows]` gather copy
    (block x d), the per-row max and argmax outputs, and the matmul workspace, covered by 10 %
    on top plus GPU_WORKSPACE_BYTES. At n=200,000, d=768 this plans 2.36 GB against a measured
    peak of 2.14 GB allocated.
    """
    block = max(1, min(block, n))
    buffers = 2 * n * d + block * n + block * block + block * d + 4 * block
    return int(1.1 * 4 * buffers) + GPU_WORKSPACE_BYTES


def dedup_exact_gpu(
    x: np.ndarray,
    threshold: float,
    block: int = 1024,
    *,
    vram_fraction: float = 0.5,
    device: str = "cuda",
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """Leader-rule dedup on the GPU with fixed preallocated buffers, same rule as the CPU path.

    All similarities are FP32 with TF32 off. Buffers are allocated once per request, so the
    allocator never fragments across blocks. The argmax runs on the device; the sequential
    leader decisions run on the host over one block at a time. On exactly equal similarities
    the earliest kept row wins, as on the CPU path.
    """
    n, d = x.shape
    if n == 0:
        return [], {}
    import torch

    block = max(1, min(int(block), n))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    free = torch.cuda.mem_get_info()[0]
    if dedup_vram_bytes(n, d, block) > vram_fraction * free:
        raise GpuMemoryBudgetExceeded("planned GPU buffers exceed the VRAM budget")

    return _run_then_release(torch, _dedup_exact_gpu_impl, x, threshold, block, device)


def _run_then_release(torch, impl, *args):
    """Run `impl` and give its GPU buffers back to the driver afterwards.

    Every tensor, view and loop temporary lives in the `impl` frame, so they are all gone
    when `impl` returns and `empty_cache()` can release the cached blocks. On an exception
    the traceback still references that frame (and the caller keeps the exception for its
    CPU fallback), so the finished frames' locals are cleared first. Without this the idle
    sidecar keeps the request's VRAM reserved, and torch's own cache shrinks the
    `mem_get_info()` budget of the next request.
    """
    try:
        return impl(*args)
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        torch.cuda.empty_cache()


def _dedup_exact_gpu_impl(x, threshold, block, device):
    import torch

    n, d = x.shape
    xg = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    kept_mat = torch.empty((n, d), dtype=torch.float32, device=device)
    s_buf = torch.empty(block * n, dtype=torch.float32, device=device)
    gram_buf = torch.empty(block * block, dtype=torch.float32, device=device)
    kept_idx = np.empty(n, np.int64)
    kept_n = 0
    dropped: dict[int, tuple[int, float]] = {}
    cut = threshold - TOL
    for b0 in range(0, n, block):
        blk = xg[b0 : b0 + block]
        b = blk.shape[0]
        if kept_n:
            s = s_buf[: b * kept_n].view(b, kept_n)
            torch.matmul(blk, kept_mat[:kept_n].T, out=s)
            # torch.argmax returns the first maximal index (documented); max(dim=1) does not
            # promise which index it returns on ties. kept_mat is in index order, so the first
            # maximum is the earliest kept row, as numpy.argmax picks on the CPU path.
            am_t = s.argmax(dim=1)
            mx_t = s.gather(1, am_t.unsqueeze(1)).squeeze(1)
            mx = mx_t.cpu().numpy()
            am = am_t.cpu().numpy()
        else:
            am = np.zeros(b, np.int64)
            mx = np.full(b, -2, np.float32)
        g = gram_buf[: b * b].view(b, b)
        torch.matmul(blk, blk.T, out=g)
        gram = g.cpu().numpy()
        local: list[int] = []
        for r in range(b):
            j = b0 + r
            best_sim, best_idx = float(mx[r]), (int(kept_idx[am[r]]) if kept_n else -1)
            if local:
                gs = gram[r, local]
                k = int(gs.argmax())
                if best_idx < 0 or gs[k] > best_sim:
                    best_sim, best_idx = float(gs[k]), b0 + local[k]
            if best_idx >= 0 and best_sim >= cut:
                dropped[j] = (best_idx, _clip(best_sim))
                continue
            local.append(r)
        if local:
            rows = torch.as_tensor(local, dtype=torch.long, device=device)
            kept_mat[kept_n : kept_n + len(local)] = blk[rows]
            for r in local:
                kept_idx[kept_n] = b0 + r
                kept_n += 1
    return kept_idx[:kept_n].tolist(), dropped


def cluster_gpu(
    x: np.ndarray,
    k: int,
    *,
    seed: int = 1234,
    nepochs: int = 5,
    unused_threshold: float = DEFAULT_UNUSED_THRESHOLD,
    vram_fraction: float = 0.5,
) -> ClusterResult:
    """Spherical e-means on the GPU through emeans-core, centered BF16 cast, FP32 labels.

    The plain BF16 cast loses recall on unit vectors in a tight cone, so the cast is centered
    on the data mean.
    emeans-core refuses up front with GpuMemoryError when its memory estimate exceeds
    `vram_fraction` of the free VRAM, and never falls back to the CPU itself: the caller
    decides. Labels and similarities come from an FP32 assignment to the final centroids.
    """
    n = x.shape[0]
    if k >= n:
        raise ValueError("cluster_gpu needs k < n")
    import torch

    return _run_then_release(
        torch, _fit_on_core, x, k, seed, nepochs, unused_threshold, vram_fraction
    )


STOCK_GPU_ENGINE = "faiss.contrib.e_means.QuantizedEmeans"
ROCM_GPU_ENGINE = "emeans_rocm.QuantizedEmeans"


def _fit_on_core(x, k, seed, nepochs, unused_threshold, vram_fraction):
    out = emeans_core.fit(
        x,
        k,
        spherical=True,
        device="gpu",
        init="sample",
        precision="bf16-centered",
        nepochs=nepochs,
        seed=seed,
        unused_threshold=unused_threshold,
        cpu_fallback=False,
        gpu_memory_strict=True,
        gpu_memory_fraction=vram_fraction,
    )
    log.info("gpu cluster rung=%s precision=%s", out.info.get("rung"), out.precision)
    labels = np.asarray(out.labels, dtype=np.int64)
    return ClusterResult(
        labels=labels,
        centroids=np.ascontiguousarray(out.centroids, dtype=np.float32),
        similarities=np.asarray(out.scores, dtype=np.float32),
        sizes=np.bincount(labels, minlength=k).astype(np.int64),
        k=k,
        train_ms=out.info["train_ns"] / 1e6,
        assign_ms=out.info["assign_ns"] / 1e6,
        trained=True,
        quantizer="bf16_centered" if out.precision == "bf16-centered" else out.precision,
        # emeans-core reports no class name: emeans-rocm's QuantizedEmeans ran when its version is
        # set, else core's stock GPU e-means from faiss.contrib.e_means.
        engine=(
            ROCM_GPU_ENGINE if out.info.get("emeans_rocm_version") is not None else STOCK_GPU_ENGINE
        ),
    )
