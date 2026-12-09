"""Hardware tests: GPU results against CPU results on a real AMD or NVIDIA device.

Local only. Run with: python -m pytest -o addopts="" -m gpu tests/test_gpu_live.py
Check `scripts/gpu_idle_check.sh` first.
"""

import emeans_core
import numpy as np
import pytest
from conftest import b64
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")

from emeans_server.app import create_app
from emeans_server.core import engine
from emeans_server.core.cluster import cluster
from emeans_server.core.dedup import TOL, dedup_exact
from emeans_server.core.gpu import cluster_gpu, dedup_exact_gpu
from emeans_server.settings import Settings

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
]

AUTH = {"Authorization": "Bearer k"}
D = 384


@pytest.fixture(autouse=True)
def _fresh_probe():
    engine.reset_probe_cache()
    emeans_core.reset_backend_cache()
    yield
    engine.reset_probe_cache()
    emeans_core.reset_backend_cache()


def margin_safe_threshold(x: np.ndarray, margin: float = 1e-5) -> float:
    """A threshold with no pair of rows within `margin` of the cut (so CPU and GPU must agree)."""
    sims = []
    for b0 in range(0, len(x), 1000):
        s = x[b0 : b0 + 1000] @ x.T
        rows, cols = np.nonzero(s > 0.5)
        keep = cols > rows + b0
        sims.append(s[rows[keep], cols[keep]])
    v = np.sort(np.concatenate(sims).astype(np.float64))
    lo, hi = np.searchsorted(v, [np.quantile(v, 0.95), v[-1]])
    gaps = np.diff(v[lo:hi])
    i = int(gaps.argmax())
    assert gaps[i] > 2.5 * margin, "no margin-safe gap in the test data"
    cut = (v[lo + i] + v[lo + i + 1]) / 2
    return float(cut + TOL)


def test_gpu_exact_matches_cpu(clustered):
    x = clustered(25000, D, 2500, seed=3, noise=0.15)
    thr = margin_safe_threshold(x)
    kept_c, dropped_c = dedup_exact(x, thr)
    kept_g, dropped_g = dedup_exact_gpu(x, thr)
    assert 0 < len(dropped_c) < len(x) - 1000
    assert kept_g == kept_c
    assert dropped_g.keys() == dropped_c.keys()
    assert all(dropped_g[j][0] == dropped_c[j][0] for j in dropped_c)
    worst = max(abs(dropped_g[j][1] - dropped_c[j][1]) for j in dropped_c)
    assert worst < 1e-5
    print(f"exact: n={len(x)} thr={thr:.6f} dropped={len(dropped_c)} max sim diff={worst:.2e}")


def test_gpu_exact_ties(clustered):
    base = clustered(3000, D, 300, seed=4, noise=0.5)
    x = np.repeat(base, 3, axis=0)
    perm = np.random.default_rng(1).permutation(len(x))
    x = np.ascontiguousarray(x[perm])
    kept_c, dropped_c = dedup_exact(x, 0.95)
    kept_g, dropped_g = dedup_exact_gpu(x, 0.95)
    assert len(dropped_c) >= 2 * 3000 - 1
    assert kept_g == kept_c
    assert {j: v[0] for j, v in dropped_g.items()} == {j: v[0] for j, v in dropped_c.items()}


def test_gpu_exact_boundary():
    rng = np.random.default_rng(5)
    n_pairs, thr = 400, 0.95
    a = rng.normal(size=(n_pairs, D))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    p = rng.normal(size=(n_pairs, D))
    p -= (p * a).sum(1, keepdims=True) * a
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    delta = rng.uniform(-1e-6, 1e-6, size=n_pairs)
    c = thr - TOL + delta
    b = c[:, None] * a + np.sqrt(1 - c**2)[:, None] * p
    x = np.empty((2 * n_pairs, D), np.float32)
    x[0::2], x[1::2] = a, b
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    _, dropped_c = dedup_exact(x, thr)
    _, dropped_g = dedup_exact_gpu(x, thr)
    differing = set(dropped_c) ^ set(dropped_g)
    # only the second row of a pair (an odd index) can sit on the cut
    assert all(j % 2 == 1 for j in differing)
    assert len(differing) < n_pairs
    print(f"boundary: {len(differing)} of {n_pairs} cut-pairs decided differently")


def _client(**kw) -> TestClient:
    return TestClient(create_app(Settings(api_key="k", device="auto", gpu_min_n=1000, **kw)))


def test_api_dedup_dispatch_live(clustered):
    c = _client()
    small = c.post(
        "/dedup", json={"vectors": b64(clustered(500, D, 50)), "threshold": 0.95}, headers=AUTH
    )
    assert small.json()["meta"]["backend"] == "cpu"
    x = clustered(25000, D, 2500, seed=3, noise=0.15)
    big = c.post(
        "/dedup", json={"vectors": b64(x), "threshold": 0.95, "method": "exact"}, headers=AUTH
    )
    assert big.status_code == 200, big.text
    assert big.json()["meta"]["backend"] == "rocm"
    assert big.json()["kept"] == dedup_exact(x, 0.95)[0]
    h = c.get("/health", headers=AUTH).json()
    assert h["backend"] == "rocm" and h["gpu"]["enabled"] is True


def test_api_fallback_live(clustered, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("hip failure")

    monkeypatch.setattr("emeans_server.api.dedup.dedup_exact_gpu", boom)
    x = clustered(2000, D, 200)
    r = _client().post("/dedup", json={"vectors": b64(x), "method": "exact"}, headers=AUTH)
    m = r.json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_error"


def test_cluster_gpu_live(clustered):
    n, k = 20000, 400
    x = clustered(n, D, k, seed=7, noise=0.3)
    res = cluster_gpu(x, k, seed=1, nepochs=5, unused_threshold=0.1)
    assert res.trained and res.k == k
    assert res.labels.min() >= 0 and res.labels.max() < k
    assert int(res.sizes.sum()) == n and (res.sizes > 0).sum() > k // 2
    dots = np.einsum("ij,ij->i", x, res.centroids[res.labels])
    assert np.abs(dots - res.similarities).max() < 1e-4
    cpu = cluster(x, k, seed=1, nepochs=5, unused_threshold=0.1)
    print(
        f"cluster: gpu mean sim {res.similarities.mean():.4f} cpu {cpu.similarities.mean():.4f} "
        f"train_ms gpu {res.train_ms:.0f} cpu {cpu.train_ms:.0f}"
    )
    c = _client()
    r = c.post("/cluster", json={"vectors": b64(x), "k": n}, headers=AUTH)
    b = r.json()
    assert b["meta"]["trained"] is False and b["meta"]["backend"] == "cpu"
    with pytest.raises(ValueError):
        cluster_gpu(x[:50], 50)


def test_api_cluster_live(clustered):
    x = clustered(5000, D, 100, seed=8, noise=0.3)
    r = _client().post("/cluster", json={"vectors": b64(x), "k": 100}, headers=AUTH)
    assert r.status_code == 200, r.text
    assert r.json()["meta"]["backend"] == "rocm"


def test_gpu_dedup_memory_stable(clustered):
    x = clustered(50000, D, 5000, seed=9, noise=0.15)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dedup_exact_gpu(x, 0.95)
    first = torch.cuda.max_memory_reserved()
    dedup_exact_gpu(x, 0.95)
    second = torch.cuda.max_memory_reserved()
    print(f"reserved bytes: first {first} second {second}")
    assert second <= 1.5 * first


def test_gpu_reserved_memory_returns_after_call(clustered):
    """The sidecar gives the request's VRAM back once a call returns (WR-01).

    One warm-up call of each function comes first: the matmul workspace stays reserved after
    the first GPU product, so the baseline is taken after it.
    """
    x = clustered(20000, D, 2000, seed=11, noise=0.15)
    dedup_exact_gpu(x, 0.95)
    cluster_gpu(x, 64)
    before = torch.cuda.memory_reserved()
    dedup_exact_gpu(x, 0.95)
    assert torch.cuda.memory_reserved() == before
    cluster_gpu(x, 64)
    assert torch.cuda.memory_reserved() == before


# ---------- /cluster fallbacks on a real GPU, and the VRAM they leave reserved ----------

FALLBACK_N, FALLBACK_K = 20000, 400


def _post_cluster(c, x):
    r = c.post("/cluster", json={"vectors": b64(x), "k": FALLBACK_K}, headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()["meta"]


def _warm_reserved(x) -> int:
    """One GPU request first (matmul workspace, probe), then the reserved VRAM to return to."""
    assert _post_cluster(_client(), x)["backend"] == "rocm"
    return torch.cuda.memory_reserved()


def _failing_gpu_fit(monkeypatch, make_exc):
    """Wrap emeans_core.fit: GPU calls allocate 256 MiB, then raise; CPU calls run as usual."""
    real = emeans_core.fit
    calls = []

    def fit(x, k, **kw):
        if kw.get("device") != "gpu":
            return real(x, k, **kw)
        calls.append(k)
        held = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        assert held.numel() == 256 << 20
        raise make_exc()

    monkeypatch.setattr(emeans_core, "fit", fit)
    return calls


def test_cluster_memory_estimate_falls_back_live(clustered):
    x = clustered(FALLBACK_N, D, FALLBACK_K, seed=12, noise=0.3)
    before = _warm_reserved(x)
    m = _post_cluster(_client(gpu_vram_fraction=1e-4), x)
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert torch.cuda.memory_reserved() == before
    # No cooldown: a client at the default fraction still runs on the GPU.
    m = _post_cluster(_client(), x)
    assert m["backend"] == "rocm" and "fallback_reason" not in m


def test_cluster_oom_falls_back_live(clustered, monkeypatch):
    x = clustered(FALLBACK_N, D, FALLBACK_K, seed=12, noise=0.3)
    before = _warm_reserved(x)
    calls = _failing_gpu_fit(monkeypatch, lambda: torch.OutOfMemoryError("test oom"))
    c = _client()
    m = _post_cluster(c, x)
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert torch.cuda.memory_reserved() == before
    _post_cluster(c, x)
    assert len(calls) == 2  # no cooldown: the GPU is tried again
    assert torch.cuda.memory_reserved() == before


def test_cluster_gpu_error_cools_down_live(clustered, monkeypatch):
    x = clustered(FALLBACK_N, D, FALLBACK_K, seed=12, noise=0.3)
    before = _warm_reserved(x)
    calls = _failing_gpu_fit(monkeypatch, lambda: RuntimeError("test failure"))
    c = _client()
    m = _post_cluster(c, x)
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_error"
    assert torch.cuda.memory_reserved() == before
    m = _post_cluster(c, x)
    assert m["backend"] == "cpu" and "fallback_reason" not in m
    assert len(calls) == 1  # cooldown: the second request runs on the CPU
