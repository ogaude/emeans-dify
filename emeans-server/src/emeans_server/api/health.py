import importlib.metadata

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from emeans_server.core.engine import engine_versions, gpu_status, health_backend

router = APIRouter()


def _pkg_version() -> str:
    try:
        return importlib.metadata.version("emeans-server")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


@router.get("/health")
async def health(request: Request) -> dict:
    # async so a busy threadpool cannot stall credential checks; only the GPU probe
    # (which may import torch) is offloaded, and the CPU path never runs it.
    s = request.app.state.settings
    if s.device == "cpu":
        backend = health_backend(s)
        gpu_ok, reason = gpu_status(s)
    else:
        backend = await run_in_threadpool(health_backend, s)
        gpu_ok, reason = await run_in_threadpool(gpu_status, s)
    gpu = {"enabled": gpu_ok, "reason": reason}
    return {
        "status": "ok",
        "service": "emeans-server",
        "version": _pkg_version(),
        "api_version": 1,
        "backend": backend,
        "gpu": gpu,
        "engines": engine_versions(s),
        "limits": {
            "max_vectors": s.max_vectors,
            "max_dim": s.max_dim,
            "max_body_bytes": s.max_body_bytes,
        },
        "dedup": {
            "auto_hybrid": False,
            "block_cluster_size": s.dedup_cluster_size,
            "neighbor_clusters": s.dedup_neighbor_clusters,
        },
        "auth": {"required": not s.auth_disabled},
    }
