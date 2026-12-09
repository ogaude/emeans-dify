import base64
import logging
import time

import emeans_core
from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD, cluster, resolve_k
from emeans_server.core.engine import engine_versions, mark_gpu_failed, select_backend
from emeans_server.core.gpu import cluster_gpu, is_gpu_oom
from emeans_server.errors import ApiError
from emeans_server.wire import VectorsIn, decode_vectors

log = logging.getLogger("emeans_server")
router = APIRouter()


class ClusterIn(BaseModel):
    vectors: VectorsIn
    k: int | None = Field(None, ge=1)
    target_cluster_size: int | None = Field(None, ge=1)
    seed: int = Field(1234, ge=0, le=2**32 - 1)
    nepochs: int = Field(5, ge=1, le=50)
    # 0 turns cluster revival off
    unused_threshold: float = Field(DEFAULT_UNUSED_THRESHOLD, ge=0, lt=1)


@router.post("/cluster")
async def cluster_route(body: ClusterIn, request: Request) -> dict:
    s = request.app.state.settings

    def work():
        t0 = time.perf_counter()
        x = decode_vectors(body.vectors, s)
        t1 = time.perf_counter()
        n, d = x.shape
        try:
            k = resolve_k(n, body.k, body.target_cluster_size)
        except ValueError:
            raise ApiError(
                422, "k_or_target", "Provide exactly one of k or target_cluster_size"
            ) from None
        backend = "cpu" if k >= n else select_backend(n, s)
        fallback = None
        res = None
        if backend != "cpu":
            try:
                res = cluster_gpu(
                    x,
                    k,
                    seed=body.seed,
                    nepochs=body.nepochs,
                    unused_threshold=body.unused_threshold,
                    vram_fraction=s.gpu_vram_fraction,
                )
            except emeans_core.GpuMemoryError:
                # Refused up front by the memory estimate: no cooldown, the GPU stays in use.
                backend, fallback = "cpu", "gpu_vram"
            except Exception as exc:  # noqa: BLE001  any GPU failure falls back to CPU
                if is_gpu_oom(exc):
                    # Memory pressure (often another process), not a broken GPU: no cooldown.
                    log.warning("gpu cluster out of memory; using cpu")
                    backend, fallback = "cpu", "gpu_vram"
                else:
                    log.warning("gpu cluster failed (%s); using cpu", type(exc).__name__)
                    mark_gpu_failed(s)
                    backend, fallback = "cpu", "gpu_error"
        if res is None:
            res = cluster(
                x, k, seed=body.seed, nepochs=body.nepochs, unused_threshold=body.unused_threshold
            )
        return n, d, res, t0, t1, backend, fallback

    # Wait on the event loop, then decode and compute in one threadpool call while
    # holding the lock: a queued request holds no thread and no decoded arrays.
    async with request.app.state.heavy_lock:
        n, d, res, t0, t1, backend, fallback = await run_in_threadpool(work)
    log.info(
        "cluster n=%d d=%d k=%d decode_ms=%d train_ms=%d",
        n,
        d,
        res.k,
        (t1 - t0) * 1000,
        res.train_ms,
    )
    ev = engine_versions(s)
    if backend != "cpu":
        engine_name = res.engine
    else:
        engine_name = "faiss.contrib.e_means.NumpyEmeans" if res.trained else "none"
    meta = {
        "backend": backend,
        "engine": engine_name,
        "trained": res.trained,
        "spherical": True,
        "seed": body.seed,
        "nepochs": body.nepochs,
        "unused_threshold": body.unused_threshold,
        "timings_ms": {
            "decode": round((t1 - t0) * 1000),
            "train": round(res.train_ms),
            "assign": round(res.assign_ms),
        },
        "versions": {
            "emeans_core": ev["emeans_core"],
            "faiss": ev["faiss"],
            "numpy": ev["numpy"],
            "python": ev["python"],
        },
    }
    if backend != "cpu":
        meta["quantizer"] = res.quantizer
        # Tie GPU results to the GPU stack that produced them.
        meta["versions"]["torch"] = ev["torch"]
        meta["versions"]["emeans_rocm"] = ev["emeans_rocm"]
    if fallback:
        meta["fallback_reason"] = fallback
    return {
        "k": res.k,
        "k_requested": body.k,
        "target_cluster_size": body.target_cluster_size,
        "labels": res.labels.tolist(),
        "similarities": res.similarities.tolist(),
        "sizes": res.sizes.tolist(),
        "centroids": {
            "dtype": "float32",
            "shape": [int(res.centroids.shape[0]), int(res.centroids.shape[1])],
            "data": base64.b64encode(res.centroids.astype("<f4").tobytes()).decode("ascii"),
        },
        "meta": meta,
    }
