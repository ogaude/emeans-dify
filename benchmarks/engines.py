"""Clustering engines under test. Every engine returns unit-agnostic float32 centroids; quality
is scored by the shared scorer outside the engine. torch and emeans_rocm are imported lazily so
the CPU environment never needs them."""

from __future__ import annotations

import math
import time

import numpy as np

ENGINES = (
    "emeans_cpu",
    "lloyd_sklearn",
    "lloyd_faiss",
    "emeans_rocm_bf16c",
    "emeans_rocm_fp32",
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


def _emeans_cpu(x, k, seed, params):
    from faiss.contrib.e_means import NumpyEmeans

    d = x.shape[1]
    em = NumpyEmeans(
        d,
        k,
        nepochs=params["emeans_epochs"],
        seed=seed,
        spherical=True,
        unused_threshold=params["unused_threshold"],
    )
    t0 = time.perf_counter()
    em.train(x)
    train_s = time.perf_counter() - t0
    return {
        "centroids": np.ascontiguousarray(em.centroids, dtype=np.float32),
        "train_s": train_s,
        "iterations": params["emeans_epochs"],
        "extras": {"unused_threshold": params["unused_threshold"]},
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


def _emeans_rocm(x, k, seed, params, centered_bf16: bool):
    import torch
    from emeans_rocm import QuantizedEmeans
    from emeans_rocm.quantizer import CastQuantizer

    d = x.shape[1]
    t0 = time.perf_counter()
    xg = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to("cuda")
    torch.cuda.synchronize()
    h2d_s = time.perf_counter() - t0

    quantizer = None
    if centered_bf16:
        quantizer = CastQuantizer(d, torch.bfloat16, center=True)
        quantizer.train(xg[:100_000])
        quantizer.to(xg.device)
    em = QuantizedEmeans(
        d,
        k,
        nepochs=params["emeans_epochs"],
        seed=seed,
        spherical=True,
        unused_threshold=params["unused_threshold"],
        quantizer=quantizer,
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    em.train(xg)
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t1
    centroids = em.centroids  # same accessor as the sidecar's cluster_gpu and gpu_recall.py
    cents = centroids.detach().float().cpu().numpy() if hasattr(centroids, "detach") else centroids
    return {
        "centroids": np.ascontiguousarray(cents, dtype=np.float32),
        "train_s": train_s,
        "iterations": params["emeans_epochs"],
        "extras": {
            "h2d_s": h2d_s,
            "gpu": torch.cuda.get_device_name(0),
            "hip": torch.version.hip,
            "peak_mem_bytes": int(torch.cuda.max_memory_allocated()),
            "quantizer": "bf16_centered" if centered_bf16 else "fp32",
            "unused_threshold": params["unused_threshold"],
        },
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
    if name == "emeans_cpu":
        return _emeans_cpu(x, k, seed, params)
    if name == "lloyd_sklearn":
        return _lloyd_sklearn(x, k, seed, params)
    if name == "lloyd_faiss":
        return _lloyd_faiss(x, k, seed, params)
    if name == "emeans_rocm_bf16c":
        return _emeans_rocm(x, k, seed, params, centered_bf16=True)
    if name == "emeans_rocm_fp32":
        return _emeans_rocm(x, k, seed, params, centered_bf16=False)
    if name == "_sleep":
        return _sleep(x, k, seed, params)
    raise ValueError(f"unknown engine: {name}")
