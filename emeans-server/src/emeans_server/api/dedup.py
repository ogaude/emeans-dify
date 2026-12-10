import logging
import time
from typing import Literal

import emeans_core
from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from emeans_server.core.cluster import cluster, resolve_k
from emeans_server.core.dedup import TOL, dedup_exact, dedup_hybrid, groups_from_dropped
from emeans_server.core.engine import engine_versions, mark_gpu_failed, select_backend
from emeans_server.core.gpu import dedup_exact_gpu_report, is_gpu_oom
from emeans_server.settings import Settings
from emeans_server.wire import VectorsIn, decode_vectors

log = logging.getLogger("emeans_server")
router = APIRouter()


class DedupIn(BaseModel):
    vectors: VectorsIn
    threshold: float = Field(0.95, gt=0, le=1)
    method: Literal["auto", "exact", "hybrid"] = "auto"
    neighbor_clusters: int | None = Field(None, ge=1, le=64)
    block_cluster_size: int | None = Field(None, ge=2, le=10000)


def resolve_auto(s: Settings) -> tuple[str, str]:
    """Resolve `method: auto` to (method, auto_reason): always exact.

    Hybrid was slower than exact at every n up to EMEANS_MAX_VECTORS on CPU and on gfx1200
    (README "GPU results"), and GPU blocking lost recall. The auto reason comes from
    EMEANS_DEVICE alone, without a GPU probe. The exact path itself does probe: with
    EMEANS_DEVICE not `cpu`, the first exact request with n >= EMEANS_GPU_MIN_N runs the
    one-time GPU probe in select_backend (it imports torch and starts a GPU context, about
    1.2 s on the host, inside the heavy lock); later requests reuse the cached answer.
    """
    if s.device == "cpu":
        return "exact", "cpu_backend"
    return "exact", "hybrid_not_faster"


@router.post("/dedup")
async def dedup(body: DedupIn, request: Request) -> dict:
    s = request.app.state.settings

    def work():
        t0 = time.perf_counter()
        x = decode_vectors(body.vectors, s)
        t1 = time.perf_counter()
        n = x.shape[0]
        auto_reason = None
        if body.method == "auto":
            used, auto_reason = resolve_auto(s)
        else:
            used = body.method
        m = (
            body.neighbor_clusters
            if body.neighbor_clusters is not None
            else (s.dedup_neighbor_clusters)
        )
        size = body.block_cluster_size or s.dedup_cluster_size
        k = resolve_k(n, None, size)
        fallback = None
        backend = "cpu"
        hybrid = None
        t_cluster = None
        if used == "hybrid" and k <= m + 1:
            used, fallback = "exact", "probe_covers_all_clusters"
        if used == "hybrid":
            res = cluster(x, k)
            t_cluster = time.perf_counter()
            kept, dropped = dedup_hybrid(
                x, body.threshold, res.labels, res.centroids, m, block=s.dedup_block
            )
            hybrid = {
                "k": res.k,
                "k_nonempty": int((res.sizes > 0).sum()),
                "neighbor_clusters": m,
                "block_cluster_size": size,
            }
        else:
            backend = select_backend(n, s)
            gpu_result = None
            if backend != "cpu":
                # Fallback mapping. Memory pressure is not a broken GPU: "gpu_vram", no
                # cooldown. Anything else is "gpu_error" with the cooldown. A MemoryError is not
                # special-cased: it is a gpu_error and the CPU runs the check again, as in v1.0.
                # Only codes and class names are logged, never core's reason or exception text.
                try:
                    kept, dropped, info = dedup_exact_gpu_report(
                        x,
                        body.threshold,
                        block=s.dedup_block,
                        vram_fraction=s.gpu_vram_fraction,
                    )
                except emeans_core.GpuMemoryError:
                    backend, fallback = "cpu", "gpu_vram"
                except Exception as exc:  # noqa: BLE001  any GPU failure falls back to CPU
                    if is_gpu_oom(exc):
                        log.warning("gpu dedup out of memory; using cpu")
                        backend, fallback = "cpu", "gpu_vram"
                    else:
                        log.warning("gpu dedup failed (%s); using cpu", type(exc).__name__)
                        mark_gpu_failed(s)
                        backend, fallback = "cpu", "gpu_error"
                else:
                    gpu_result = kept, dropped
                    if info["check_device"] != "gpu":
                        # emeans-core already ran the check again on its CPU path: keep that
                        # result and report where it ran.
                        code = info.get("check_fallback_code")
                        log.warning("gpu dedup check ran on cpu (code %s)", code)
                        backend = "cpu"
                        if code in ("gpu_memory", "host_memory"):
                            fallback = "gpu_vram"
                        else:
                            mark_gpu_failed(s)
                            fallback = "gpu_error"
            if gpu_result is not None:
                kept, dropped = gpu_result
            else:
                kept, dropped = dedup_exact(x, body.threshold, block=s.dedup_block)
        return (
            x.shape,
            kept,
            dropped,
            t0,
            t1,
            time.perf_counter(),
            used,
            fallback,
            hybrid,
            t_cluster,
            auto_reason,
            backend,
        )

    # Wait on the event loop, then decode and compute in one threadpool call while
    # holding the lock: a queued request holds no thread and no decoded arrays.
    async with request.app.state.heavy_lock:
        (
            (n, d),
            kept,
            dropped,
            t0,
            t1,
            t2,
            used,
            fallback,
            hybrid,
            tc,
            auto_reason,
            backend,
        ) = await run_in_threadpool(work)
    log.info(
        "dedup method=%s n=%d d=%d n_kept=%d decode_ms=%d dedup_ms=%d",
        used,
        n,
        d,
        len(kept),
        (t1 - t0) * 1000,
        (t2 - t1) * 1000,
    )
    ev = engine_versions(s)
    timings = {"decode": round((t1 - t0) * 1000)}
    if tc is not None:
        timings["cluster"] = round((tc - t1) * 1000)
    timings["dedup"] = round((t2 - (tc if tc is not None else t1)) * 1000)
    meta = {
        "method": used,
        "method_requested": body.method,
        "backend": backend,
        "block": s.dedup_block,
        "timings_ms": timings,
        "versions": {
            "emeans_server": _server_version(),
            "emeans_core": ev["emeans_core"],
            "faiss": ev["faiss"],
            "numpy": ev["numpy"],
        },
    }
    if backend != "cpu":
        # Tie GPU results to the GPU stack that produced them.
        meta["versions"]["torch"] = ev["torch"]
        meta["versions"]["emeans_rocm"] = ev["emeans_rocm"]
    if fallback:
        meta["fallback_reason"] = fallback
    if auto_reason:
        meta["auto_reason"] = auto_reason
    if hybrid:
        meta["hybrid"] = hybrid
    return {
        "kept": kept,
        "dropped": [
            {"index": j, "kept_index": k, "similarity": sim}
            for j, (k, sim) in sorted(dropped.items())
        ],
        "groups": groups_from_dropped(kept, dropped),
        "stats": {"n": n, "n_kept": len(kept), "threshold": body.threshold, "tolerance": TOL},
        "meta": meta,
    }


def _server_version() -> str:
    from emeans_server.api.health import _pkg_version

    return _pkg_version()
