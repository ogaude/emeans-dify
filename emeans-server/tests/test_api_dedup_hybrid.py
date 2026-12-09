from importlib.metadata import version

import pytest
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer test-key"}


def client(**kw) -> TestClient:
    return TestClient(create_app(Settings(api_key="test-key", **kw)))


def post(c, x, **body):
    return c.post("/dedup", json={"vectors": b64(x), "threshold": 0.9, **body}, headers=AUTH)


def test_auto_picks_exact_on_cpu_backend(clustered):
    x = clustered(1200, 16, 30, seed=1, noise=0.3)
    r = post(client(dedup_hybrid_min_n=100), x)
    assert r.status_code == 200, r.text
    b = r.json()
    m = b["meta"]
    assert m["method"] == "exact" and m["method_requested"] == "auto"
    assert m["auto_reason"] == "cpu_backend"
    assert "hybrid" not in m and "cluster" not in m["timings_ms"]
    assert {"kept", "dropped", "groups", "stats"} <= set(b)


def test_explicit_hybrid_still_runs_on_cpu(clustered):
    x = clustered(1200, 16, 30, seed=1, noise=0.3)
    m = post(client(dedup_hybrid_min_n=100), x, method="hybrid").json()["meta"]
    assert m["method"] == "hybrid" and m["method_requested"] == "hybrid"
    assert "auto_reason" not in m
    assert {"k", "neighbor_clusters", "block_cluster_size"} <= set(m["hybrid"])
    assert "cluster" in m["timings_ms"]
    assert m["versions"]["emeans_core"] == version("emeans-core")


def fake_gpu(monkeypatch, found=True):
    # Stub only the GPU probe so no GPU stack is imported; it is used by /health only.
    detail = ("rocm", "GPU available") if found else (None, "no GPU available")
    monkeypatch.setattr("emeans_server.core.engine.probe_gpu_detail", lambda: detail)


def test_auto_exact_on_gpu_sidecar(clustered, monkeypatch):
    fake_gpu(monkeypatch)
    x = clustered(1200, 16, 30, seed=1, noise=0.3)
    s = Settings(api_key="test-key", device="auto", dedup_hybrid_min_n=100)
    m = post(TestClient(create_app(s)), x).json()["meta"]
    assert m["method"] == "exact" and m["method_requested"] == "auto"
    assert m["auto_reason"] == "hybrid_not_faster"
    assert "hybrid" not in m
    h = TestClient(create_app(s)).get("/health", headers=AUTH).json()
    assert h["gpu"]["enabled"] is True and h["dedup"]["auto_hybrid"] is False
    assert "hybrid_min_n" not in h["dedup"]


def test_auto_exact_when_gpu_device_set_but_probe_fails(clustered, monkeypatch):
    fake_gpu(monkeypatch, found=False)
    x = clustered(1200, 16, 30, seed=1, noise=0.3)
    s = Settings(api_key="test-key", device="auto", dedup_hybrid_min_n=100)
    m = post(TestClient(create_app(s)), x).json()["meta"]
    assert m["method"] == "exact" and m["auto_reason"] == "hybrid_not_faster"
    h = TestClient(create_app(s)).get("/health", headers=AUTH).json()
    assert h["gpu"]["enabled"] is False and h["dedup"]["auto_hybrid"] is False


def test_dedup_never_probes_gpu(clustered, monkeypatch):
    calls = []

    def probe():
        calls.append(1)
        return ("rocm", "GPU available")

    monkeypatch.setattr("emeans_server.core.engine.probe_gpu_detail", probe)
    x = clustered(1200, 16, 30, seed=1, noise=0.3)
    c = TestClient(create_app(Settings(api_key="test-key", device="auto")))
    for method in ("auto", "hybrid"):
        assert post(c, x, method=method).status_code == 200
    assert calls == []


def test_explicit_hybrid_runs_on_gpu_sidecar(clustered, monkeypatch):
    fake_gpu(monkeypatch)
    x = clustered(1200, 16, 30, seed=1, noise=0.3)
    c = TestClient(create_app(Settings(api_key="test-key", device="auto")))
    m = post(c, x, method="hybrid").json()["meta"]
    assert m["method"] == "hybrid" and "hybrid" in m


def test_exact_forced_and_auto_below_min_n(clustered):
    x = clustered(600, 16, 30, seed=1, noise=0.3)
    b = post(client(dedup_hybrid_min_n=100), x, method="exact").json()
    assert b["meta"]["method"] == "exact" and "hybrid" not in b["meta"]
    b = post(client(), x).json()
    assert b["meta"]["method"] == "exact" and b["meta"]["method_requested"] == "auto"


def test_hybrid_falls_back_when_probe_covers_all(clustered):
    x = clustered(40, 16, 5, seed=1, noise=0.3)
    b = post(client(), x, method="hybrid", block_cluster_size=50).json()
    m = b["meta"]
    assert m["method"] == "exact" and m["method_requested"] == "hybrid"
    assert m["fallback_reason"] == "probe_covers_all_clusters"


@pytest.mark.parametrize(
    "body",
    [
        {"method": "fast"},
        {"neighbor_clusters": 0},
        {"neighbor_clusters": 65},
        {"block_cluster_size": 1},
    ],
)
def test_bad_params_422(clustered, body):
    r = post(client(), clustered(20, 8, 2), **body)
    assert r.status_code == 422
    assert "error" in r.json()


def test_dedup_requires_key(clustered):
    r = client().post("/dedup", json={"vectors": b64(clustered(5, 4, 1))})
    assert r.status_code == 401


def test_health_reports_dedup_block():
    r = client().get("/health", headers=AUTH)
    assert r.json()["dedup"] == {
        "auto_hybrid": False,
        "block_cluster_size": 50,
        "neighbor_clusters": 16,
    }
