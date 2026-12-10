"""Clustering engines under test. Every engine returns unit-agnostic float32 centroids; quality
is scored by the shared scorer outside the engine. e-means runs through emeans_core.fit on the CPU
and on the GPU (emeans-core picks the GPU engine itself and the GPU keys accept only runs that
emeans-core reports as emeans-rocm on the rocm-triton rung; its `native` and `native-stock` rungs
are refused; this module never imports emeans_rocm).
torch is imported lazily, for the GPU keys only, so the CPU environment never needs it."""

from __future__ import annotations

import math
import re
import time

import numpy as np

ENGINES = (
    "emeans_core_cpu",
    "lloyd_sklearn",
    "lloyd_faiss",
    "emeans_core_gpu_bf16c",
    "emeans_core_gpu_fp32",
)
TEST_ENGINES = ("_sleep",)

EMEANS_EPOCHS = 5
LLOYD_ITERS = 25
UNUSED_THRESHOLD = 0.1


def default_params() -> dict:
    return {
        "emeans_epochs": EMEANS_EPOCHS,
        "lloyd_iters": LLOYD_ITERS,
        "unused_threshold": UNUSED_THRESHOLD,
        "spherical": True,
    }


def _lloyd_sklearn(x, k, seed, params):
    from sklearn.cluster import KMeans

    km = KMeans(
        n_clusters=k,
        init="random",
        n_init=1,
        max_iter=params["lloyd_iters"],
        algorithm="lloyd",
        random_state=seed,
    )
    t0 = time.perf_counter()
    km.fit(x)
    train_s = time.perf_counter() - t0
    return {
        "centroids": np.ascontiguousarray(km.cluster_centers_, dtype=np.float32),
        "train_s": train_s,
        "iterations": int(km.n_iter_),
        "extras": {"init": "random", "n_init": 1, "max_iter": params["lloyd_iters"]},
    }


def _lloyd_faiss(x, k, seed, params):
    import faiss

    n, d = x.shape
    mppc = math.ceil(n / k) + 1
    km = faiss.Kmeans(
        d,
        k,
        niter=params["lloyd_iters"],
        nredo=1,
        seed=seed,
        spherical=True,
        max_points_per_centroid=mppc,
        verbose=False,
    )
    t0 = time.perf_counter()
    km.train(x)
    train_s = time.perf_counter() - t0
    return {
        "centroids": np.ascontiguousarray(km.centroids, dtype=np.float32),
        "train_s": train_s,
        "iterations": params["lloyd_iters"],
        "extras": {"max_points_per_centroid": mppc, "nredo": 1, "spherical": True},
    }


class GpuFallbackRefused(RuntimeError):
    """A GPU engine whose fit ran on another backend, in another precision, on another engine
    than emeans-rocm or on another rung than rocm-triton. cell.py records the class name only,
    so the cell reads `error (GpuFallbackRefused)` rather than a generic error."""


GPU_PRECISION = {"emeans_core_gpu_bf16c": "bf16-centered", "emeans_core_gpu_fp32": "fp32"}
QUANTIZER_NAME = {"bf16-centered": "bf16_centered", "fp32": "fp32"}
# emeans-core's tuned emeans-rocm rung (its `_select.ROCM_TRITON_RUNG`), kept local because core
# does not export it.
ROCM_TRITON_RUNG = "rocm-triton"
# Core's gpu_engine_source label: "emeans-rocm" plus a normalized PEP 440 version
# (importlib.metadata reports the dist's version as declared; emeans-rocm publishes normalized
# versions) or "(source checkout)". Core never emits a bare "emeans-rocm".
ROCM_ENGINE_RE = re.compile(
    r"emeans-rocm (?:(?:\d+!)?\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
    r"(?:\+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)?|\(source checkout\))"
)


def require_rocm_engine(info: dict) -> None:
    """Refuse a fit that did not run on the tuned emeans-rocm path. A GPU benchmark row means
    emeans-rocm on the rocm-triton rung: core's `native` rung runs emeans-rocm's PyTorch kernels
    and its `native-stock` rung runs stock faiss, and neither is recorded as a GPU row. Used by
    engines.py and gpu_recall.py."""
    engine = info.get("engine")
    if not (isinstance(engine, str) and ROCM_ENGINE_RE.fullmatch(engine)):
        raise GpuFallbackRefused(f"engine mismatch: expected emeans-rocm, ran {engine!r}")
    rung = info.get("rung")
    if rung != ROCM_TRITON_RUNG:
        raise GpuFallbackRefused(f"rung mismatch: expected {ROCM_TRITON_RUNG}, ran {rung!r}")


def _emeans_core(x, k, seed, params, *, device, precision):
    """e-means through emeans_core.fit with the sidecar's recipe. GPU runs refuse any fallback:
    a run that did not happen on the GPU in the requested precision, or that ran on another engine
    than emeans-rocm or another rung than rocm-triton, raises GpuFallbackRefused instead of
    producing a mislabelled record."""
    import emeans_core

    kwargs = {
        "spherical": True,
        "init": "sample",
        "nepochs": params["emeans_epochs"],
        "seed": seed,
        "unused_threshold": params["unused_threshold"],
        "device": device,
    }
    torch = None
    if device == "gpu":
        import torch

        kwargs["precision"] = precision
        kwargs["cpu_fallback"] = False
        torch.cuda.reset_peak_memory_stats()
    out = emeans_core.fit(np.ascontiguousarray(x, dtype=np.float32), k, **kwargs)
    info = out.info
    if device == "gpu":
        if out.backend != "gpu":
            raise GpuFallbackRefused(f"backend mismatch: requested gpu, ran {out.backend}")
        if out.precision != precision:
            raise GpuFallbackRefused(
                f"precision mismatch: requested {precision}, ran {out.precision}"
            )
        require_rocm_engine(info)
    extras = {
        "unused_threshold": params["unused_threshold"],
        "backend": out.backend,
        "precision": out.precision,
        "engine": info.get("engine"),
        "backend_detail": info.get("backend_detail"),
        "rung": info.get("rung"),
        "assign_s": (info.get("assign_ns") or 0) / 1e9,
    }
    if device == "gpu":
        extras.update(
            {
                "h2d_s": (info.get("transfer_ns") or 0) / 1e9,
                "gpu": info.get("device_name"),
                "hip": torch.version.hip,
                "emeans_rocm_version": info.get("emeans_rocm_version"),
                "memory_estimate_bytes": info.get("memory_estimate_bytes"),
                "quantizer": QUANTIZER_NAME[precision],
                "peak_mem_bytes": int(torch.cuda.max_memory_allocated()),
            }
        )
    return {
        "centroids": np.ascontiguousarray(out.centroids, dtype=np.float32),
        "train_s": info["train_ns"] / 1e9,
        "iterations": params["emeans_epochs"],
        "extras": extras,
    }


def _sleep(x, k, seed, params):
    time.sleep(params.get("sleep_s", 60))
    return {
        "centroids": np.ascontiguousarray(x[:k], dtype=np.float32),
        "train_s": 0.0,
        "iterations": 0,
        "extras": {},
    }


def run_engine(name: str, x: np.ndarray, k: int, *, seed: int, params: dict) -> dict:
    """Train `name` on x with k clusters. Returns centroids, train_s, iterations, extras."""
    if name == "emeans_core_cpu":
        return _emeans_core(x, k, seed, params, device="cpu", precision="fp32")
    if name == "lloyd_sklearn":
        return _lloyd_sklearn(x, k, seed, params)
    if name == "lloyd_faiss":
        return _lloyd_faiss(x, k, seed, params)
    if name in GPU_PRECISION:
        return _emeans_core(x, k, seed, params, device="gpu", precision=GPU_PRECISION[name])
    if name == "_sleep":
        return _sleep(x, k, seed, params)
    raise ValueError(f"unknown engine: {name}")
