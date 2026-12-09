"""GPU exact dedup and GPU clustering, both through emeans-core.

torch is imported inside the functions only, so the CPU path never loads it. Both run in
emeans-core (clustering drives emeans-rocm); this module only maps their results and releases
the VRAM.
"""

import logging
import traceback

import emeans_core
import numpy as np

from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD, ClusterResult
from emeans_server.core.dedup import _kept_dropped

log = logging.getLogger("emeans_server")


def is_gpu_oom(exc: BaseException) -> bool:
    """True for torch's out-of-memory error, checked by class name so torch is not imported."""
    return any(c.__name__ == "OutOfMemoryError" for c in type(exc).__mro__)


def dedup_exact_gpu_report(
    x: np.ndarray,
    threshold: float,
    block: int = 1024,
    *,
    vram_fraction: float = 0.5,
) -> tuple[list[int], dict[int, tuple[int, float]], dict]:
    """Leader-rule dedup comparing every pair on the GPU through emeans-core, same rule as the CPU.

    Returns (kept, dropped, info). Candidates are scored in FP32 on the GPU; similarities near
    the cut are computed again in float64. emeans-core refuses up front with GpuMemoryError
    when its memory estimate exceeds `vram_fraction` of the free VRAM. A check that fails once
    started is redone on emeans-core's CPU path: then `info["check_device"]` is "cpu" and
    `info["check_fallback_code"]` says why.
    """
    if x.shape[0] == 0:
        return [], {}, {"check_device": "gpu", "check_fallback_code": None}
    import torch

    return _run_then_release(torch, _dedup_on_core, x, threshold, block, vram_fraction)


def dedup_exact_gpu(
    x: np.ndarray,
    threshold: float,
    block: int = 1024,
    *,
    vram_fraction: float = 0.5,
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """(kept, dropped) of dedup_exact_gpu_report, for callers that do not need `info`."""
    return dedup_exact_gpu_report(x, threshold, block, vram_fraction=vram_fraction)[:2]


def _dedup_on_core(x, threshold, block, vram_fraction):
    report = emeans_core.dedup(
        x,
        threshold=threshold,
        exact=True,
        device="gpu",
        tie_break="index",
        block_size=max(1, int(block)),
        cpu_fallback=False,
        gpu_memory_strict=True,
        gpu_memory_fraction=vram_fraction,
    )
    kept, dropped = _kept_dropped(report)
    info = {
        "check_device": report.info["check_device"],
        "check_fallback_code": report.info.get("check_fallback_code"),
    }
    return kept, dropped, info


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
