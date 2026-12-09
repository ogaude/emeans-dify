from importlib.metadata import version

import numpy as np
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer test-key"}


def client(**kw) -> TestClient:
    return TestClient(create_app(Settings(api_key="test-key", **kw)))


def test_livez_public():
    r = client().get("/livez")
    assert r.status_code == 200
    assert r.json() == {"status": "alive"}


def test_health_requires_key():
    r = client().get("/health")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_health_with_key():
    r = client().get("/health", headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "emeans-server"
    assert body["backend"] == "cpu"
    assert body["limits"]["max_vectors"] == 50000
    assert body["engines"]["emeans_core"] == version("emeans-core")
    assert body["engines"]["torch"] is None
    assert "test-key" not in r.text


def test_dedup_happy_path():
    x = np.eye(4, dtype=np.float32)
    x[2] = x[0]
    r = client().post("/dedup", json={"vectors": b64(x), "threshold": 0.95}, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["kept"] == [0, 1, 3]
    assert len(body["dropped"]) == 1
    d = body["dropped"][0]
    assert d["index"] == 2 and d["kept_index"] == 0
    assert abs(d["similarity"] - 1.0) < 1e-5
    assert body["groups"][0]["kept_index"] == 0
    assert body["groups"][0]["members"][0]["index"] == 2


def test_every_route_but_livez_requires_key():
    import sys

    app = create_app(Settings(api_key="test-key"))
    c = TestClient(app)
    routes = [
        (method, path)
        for path, item in app.openapi()["paths"].items()
        if path != "/livez"
        for method in item
    ]
    assert {p for _, p in routes} >= {"/health", "/dedup"}
    for method, path in routes:
        assert c.request(method.upper(), path).status_code == 401, (method, path)
    assert "torch" not in sys.modules


def test_wrong_key_and_basic_scheme():
    c = client()
    assert c.get("/health", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.get("/health", headers={"Authorization": "Basic test-key"}).status_code == 401


def test_auth_disabled():
    c = TestClient(create_app(Settings(auth_disabled=True)))
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["auth"]["required"] is False
    x = np.eye(2, dtype=np.float32)
    assert c.post("/dedup", json={"vectors": b64(x)}).status_code == 200


def test_cpu_path_never_imports_torch():
    import sys

    c = client()
    r = c.get("/health", headers=AUTH)
    assert r.json()["engines"]["torch"] is None
    c.post("/dedup", json={"vectors": b64(np.eye(3, dtype=np.float32))}, headers=AUTH)
    assert "torch" not in sys.modules


def test_select_backend_cpu_and_probe_failure(monkeypatch):
    from emeans_server.core import engine

    assert engine.select_backend(10**9, Settings(api_key="k")) == "cpu"
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    s = Settings(api_key="k", device="auto", gpu_min_n=1)
    assert engine.probe_gpu() is None
    assert engine.select_backend(10, s) == "cpu"
