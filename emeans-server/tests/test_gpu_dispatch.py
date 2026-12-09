import logging

import pytest
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.core import engine
from emeans_server.core.dedup import dedup_exact
from emeans_server.core.gpu import GpuMemoryBudgetExceeded
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer k"}


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(engine, "probe_gpu_detail", lambda: ("rocm", "GPU available"))


def client(**kw) -> TestClient:
    kw.setdefault("gpu_min_n", 10)
    return TestClient(create_app(Settings(api_key="k", device="auto", **kw)))


def post_dedup(c, x, **body):
    return c.post("/dedup", json={"vectors": b64(x), "threshold": 0.9, **body}, headers=AUTH)


def fake_dedup(monkeypatch, behavior):
    calls = []

    def fake(x, threshold, block=1024, **kw):
        calls.append((x.shape[0], threshold))
        if isinstance(behavior, Exception):
            raise behavior
        return behavior(x, threshold, block)

    monkeypatch.setattr("emeans_server.api.dedup.dedup_exact_gpu", fake)
    return calls


def test_small_n_stays_cpu(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    m = post_dedup(client(gpu_min_n=100), clustered(50, 8, 5)).json()["meta"]
    assert m["backend"] == "cpu" and calls == []


def test_large_exact_uses_gpu(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    x = clustered(60, 8, 5, seed=2)
    b = post_dedup(client(), x, method="exact").json()
    assert b["meta"]["backend"] == "rocm" and calls == [(60, 0.9)]
    kept, dropped = dedup_exact(x, 0.9)
    assert b["kept"] == kept and len(b["dropped"]) == len(dropped)


def test_auto_method_uses_gpu_when_gated_in(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    m = post_dedup(client(), clustered(60, 8, 5)).json()["meta"]
    assert m["backend"] == "rocm" and len(calls) == 1


def test_gpu_error_falls_back_with_cooldown(clustered, rocm, monkeypatch, caplog):
    calls = fake_dedup(monkeypatch, RuntimeError("secret /dev/kfd detail"))
    x = clustered(60, 8, 5, seed=2)
    c = client()
    with caplog.at_level(logging.WARNING, logger="emeans_server"):
        b = post_dedup(c, x, method="exact").json()
    assert b["meta"]["backend"] == "cpu" and b["meta"]["fallback_reason"] == "gpu_error"
    assert b["kept"] == dedup_exact(x, 0.9)[0]
    assert "RuntimeError" in caplog.text and "secret" not in caplog.text
    m2 = post_dedup(c, x, method="exact").json()["meta"]
    assert m2["backend"] == "cpu" and "fallback_reason" not in m2
    assert len(calls) == 1


def test_vram_budget_falls_back_without_cooldown(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, GpuMemoryBudgetExceeded("x"))
    x = clustered(60, 8, 5)
    c = client()
    m = post_dedup(c, x, method="exact").json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    post_dedup(c, x, method="exact")
    assert len(calls) == 2


def test_hybrid_never_uses_gpu(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    m = post_dedup(client(), clustered(200, 8, 20), method="hybrid", block_cluster_size=5).json()[
        "meta"
    ]
    assert m["backend"] == "cpu" and calls == []


def test_cpu_device_never_uses_gpu(clustered, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    c = TestClient(create_app(Settings(api_key="k", gpu_min_n=1)))
    assert post_dedup(c, clustered(60, 8, 5)).json()["meta"]["backend"] == "cpu"
    assert calls == []


def post_cluster(c, x, **body):
    return c.post("/cluster", json={"vectors": b64(x), **body}, headers=AUTH)


def assert_cpu_answer(body, x, k):
    """The response is the CPU answer: cluster() on the same rows and request defaults."""
    import base64

    import numpy as np

    from emeans_server.core.cluster import cluster

    want = cluster(x, k, seed=1234, nepochs=5, unused_threshold=0.1)
    assert np.array_equal(np.asarray(body["labels"], dtype=np.int64), want.labels)
    cent = np.frombuffer(base64.b64decode(body["centroids"]["data"]), dtype="<f4")
    assert np.array_equal(cent.reshape(want.centroids.shape), want.centroids)


def fake_cluster(monkeypatch, behavior=None):
    from emeans_server.core.cluster import cluster

    calls = []

    def fake(x, k, **kw):
        calls.append((x.shape[0], k, kw))
        if behavior is not None:
            raise behavior
        kw = {key: v for key, v in kw.items() if key != "vram_fraction"}
        return cluster(x, k, **kw)

    monkeypatch.setattr("emeans_server.api.cluster.cluster_gpu", fake)
    return calls


def test_cluster_k_equals_n_skips_gpu(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch)
    x = clustered(60, 8, 5)
    for body in ({"k": 60}, {"k": 500}, {"target_cluster_size": 1}):
        m = post_cluster(client(), x, **body).json()["meta"]
        assert m["backend"] == "cpu" and m["trained"] is False and m["engine"] == "none"
    assert calls == []


def test_cluster_uses_gpu_above_gate(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch)
    x = clustered(60, 8, 5)
    m = post_cluster(client(), x, k=5, seed=7, nepochs=3, unused_threshold=0.2).json()["meta"]
    assert m["backend"] == "rocm" and m["engine"] == "emeans_rocm.QuantizedEmeans"
    assert m["quantizer"] == "bf16_centered"
    assert calls == [
        (60, 5, {"seed": 7, "nepochs": 3, "unused_threshold": 0.2, "vram_fraction": 0.5})
    ]


def test_cluster_small_n_stays_cpu(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch)
    m = post_cluster(client(gpu_min_n=100), clustered(60, 8, 5), k=5).json()["meta"]
    assert m["backend"] == "cpu" and "quantizer" not in m and calls == []


def test_cluster_gpu_error_falls_back(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch, RuntimeError("boom"))
    x = clustered(60, 8, 5)
    c = client()
    r = post_cluster(c, x, k=5)
    assert r.status_code == 200
    m = r.json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_error"
    assert m["engine"] == "faiss.contrib.e_means.NumpyEmeans"
    assert_cpu_answer(r.json(), x, 5)
    post_cluster(c, x, k=5)
    assert len(calls) == 1


def test_cluster_gpu_rejects_k_ge_n_before_torch(monkeypatch):
    import sys

    import numpy as np

    from emeans_server.core.gpu import cluster_gpu

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="k < n"):
        cluster_gpu(np.zeros((5, 4), np.float32), 5)


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.OutOfMemoryError (matched by class name)."""


@pytest.mark.parametrize("exc", [GpuMemoryBudgetExceeded("x"), OutOfMemoryError("HIP oom")])
def test_cluster_vram_pressure_falls_back_without_cooldown(clustered, rocm, monkeypatch, exc):
    calls = fake_cluster(monkeypatch, exc)
    x = clustered(60, 8, 5)
    c = client(gpu_vram_fraction=0.25)
    b = post_cluster(c, x, k=5).json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert m["engine"] == "faiss.contrib.e_means.NumpyEmeans"
    assert_cpu_answer(b, x, 5)
    post_cluster(c, x, k=5)
    assert len(calls) == 2  # no cooldown: the GPU is tried again
    assert calls[0][2]["vram_fraction"] == 0.25


def test_dedup_oom_falls_back_without_cooldown(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, OutOfMemoryError("HIP oom"))
    x = clustered(60, 8, 5)
    c = client()
    m = post_dedup(c, x, method="exact").json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    post_dedup(c, x, method="exact")
    assert len(calls) == 2


def test_cluster_vram_estimate_grows_with_inputs():
    from emeans_server.core.gpu import cluster_vram_bytes

    base = cluster_vram_bytes(100_000, 768, 2000)
    assert base >= 6 * 100_000 * 768
    assert cluster_vram_bytes(200_000, 768, 2000) > base
    assert cluster_vram_bytes(100_000, 768, 4000) > base


@pytest.mark.parametrize(
    ("n", "d", "peak_allocated"),
    # Measured peaks from benchmarks/results/gpu_dedup.jsonl (block 1024).
    [(100, 384, 84_413_440), (50_000, 768, 604_000_000), (200_000, 768, 2_140_000_000)],
)
def test_dedup_vram_plan_covers_measured_peaks(n, d, peak_allocated):
    from emeans_server.core.gpu import dedup_vram_bytes

    assert dedup_vram_bytes(n, d, 1024) >= peak_allocated
    assert dedup_vram_bytes(n, d, 1024) >= 4 * (2 * n * d + min(1024, n) * n)


def test_gpu_responses_report_gpu_stack_versions(clustered, rocm, monkeypatch):
    monkeypatch.setattr(
        "emeans_server.core.engine._version",
        lambda name: {"torch": "2.14.0+rocm10.1.0", "emeans-rocm": "0.2.11"}.get(name, "1"),
    )
    fake_dedup(monkeypatch, dedup_exact)
    fake_cluster(monkeypatch)
    c = client()
    x = clustered(60, 8, 5)
    for m in (
        post_dedup(c, x, method="exact").json()["meta"],
        post_cluster(c, x, k=5).json()["meta"],
    ):
        assert m["backend"] == "rocm"
        assert m["versions"]["torch"] == "2.14.0+rocm10.1.0"
        assert m["versions"]["emeans_rocm"] == "0.2.11"
    cpu = post_dedup(client(gpu_min_n=1000), x, method="exact").json()["meta"]
    assert cpu["backend"] == "cpu" and "torch" not in cpu["versions"]


class _Buffer:
    """Stands in for a GPU tensor: only its lifetime matters here."""


def _fake_torch(alive):
    """A torch stand-in whose empty_cache records which buffers are still referenced."""
    import types

    seen = []

    def empty_cache():
        seen.append(sum(ref() is not None for ref in alive))

    torch = types.SimpleNamespace(
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True))
        ),
        set_float32_matmul_precision=lambda _p: None,
        cuda=types.SimpleNamespace(
            mem_get_info=lambda: (1 << 40, 1 << 40), empty_cache=empty_cache
        ),
    )
    return torch, seen


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("which", ["dedup", "cluster"])
def test_gpu_buffers_released_before_empty_cache(monkeypatch, which, fails):
    """Every buffer and view of the work frame is gone when empty_cache runs (WR-01)."""
    import sys
    import weakref

    import numpy as np

    from emeans_server.core import gpu

    alive = []

    def impl(*_args):
        buf = _Buffer()
        view = buf  # a view keeps the same storage alive
        alive.append(weakref.ref(buf))
        if fails:
            raise RuntimeError("boom")
        return view and ([0], {})

    torch, seen = _fake_torch(alive)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(gpu, f"_{'dedup_exact' if which == 'dedup' else 'cluster'}_gpu_impl", impl)
    x = np.zeros((8, 4), np.float32)
    run = (
        (lambda: gpu.dedup_exact_gpu(x, 0.9))
        if which == "dedup"
        else (lambda: gpu.cluster_gpu(x, 2))
    )
    if fails:
        with pytest.raises(RuntimeError, match="boom") as info:
            run()
        assert info.value.__traceback__ is not None  # the caller still gets a traceback
    else:
        run()
    assert seen == [0]
