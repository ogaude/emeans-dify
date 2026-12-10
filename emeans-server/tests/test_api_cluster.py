import base64
from importlib.metadata import version

import numpy as np
import pytest
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer test-key"}
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")


def client(**kw) -> TestClient:
    return TestClient(create_app(Settings(api_key="test-key", **kw)))


def blobs(n_per=20, d=16):
    rng = np.random.default_rng(0)
    centers = np.eye(d, dtype=np.float32)[:3] * 3
    return np.concatenate([c + 0.05 * rng.normal(size=(n_per, d)) for c in centers]).astype(
        np.float32
    )


def test_cluster_k3_blobs():
    x = blobs()
    r = client().post(
        "/cluster",
        json={"vectors": b64(x), "k": 3, "seed": 99, "unused_threshold": 0.2},
        headers=AUTH,
    )
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["k"] == 3 and b["k_requested"] == 3 and len(b["labels"]) == 60
    assert len(b["sizes"]) == 3 and all(s > 0 for s in b["sizes"]) and sum(b["sizes"]) == 60
    assert len(b["similarities"]) == 60
    m = b["meta"]
    assert m["spherical"] is True and m["backend"] == "cpu"
    assert m["seed"] == 99 and m["unused_threshold"] == 0.2
    assert {"decode", "train", "assign"} <= set(m["timings_ms"])
    assert m["versions"]["emeans_core"] == version("emeans-core")
    c = b["centroids"]
    assert c["dtype"] == "float32" and c["shape"] == [3, 16]
    arr = np.frombuffer(base64.b64decode(c["data"]), dtype="<f4").reshape(3, 16)
    assert np.isfinite(arr).all()


def test_unused_threshold_zero_turns_revival_off():
    r = client().post(
        "/cluster",
        json={"vectors": b64(blobs()), "k": 3, "unused_threshold": 0},
        headers=AUTH,
    )
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["meta"]["unused_threshold"] == 0 and sum(b["sizes"]) == 60


@pytest.mark.parametrize("u", [-0.1, 1, 1.5])
def test_unused_threshold_out_of_range_is_422(u):
    r = client().post(
        "/cluster", json={"vectors": b64(blobs()), "k": 3, "unused_threshold": u}, headers=AUTH
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


def test_k_and_target_both_or_neither():
    v = b64(blobs())
    for body in ({"vectors": v, "k": 3, "target_cluster_size": 5}, {"vectors": v}):
        r = client().post("/cluster", json=body, headers=AUTH)
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "k_or_target"


def test_target_cluster_size():
    r = client().post(
        "/cluster", json={"vectors": b64(blobs()), "target_cluster_size": 7}, headers=AUTH
    )
    assert r.status_code == 200
    assert r.json()["k"] == 9 and r.json()["target_cluster_size"] == 7


def test_k_clamped():
    r = client().post("/cluster", json={"vectors": b64(blobs()), "k": 500}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["k"] == 60 and r.json()["k_requested"] == 500
    m = r.json()["meta"]
    assert m["trained"] is False and m["engine"] == "none"
    assert r.json()["labels"] == list(range(60))


def test_trained_meta_when_k_below_n():
    r = client().post("/cluster", json={"vectors": b64(blobs()), "k": 3}, headers=AUTH)
    m = r.json()["meta"]
    assert m["trained"] is True and m["engine"] == f"faiss-cpu {version('faiss-cpu')} NumpyEmeans"


def test_requires_key():
    r = client().post("/cluster", json={"vectors": b64(blobs()), "k": 3})
    assert r.status_code == 401


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_out_of_range_seed_is_json_422(seed):
    r = client().post(
        "/cluster", json={"vectors": b64(blobs()), "k": 3, "seed": seed}, headers=AUTH
    )
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["code"] == "invalid_request"
    assert "seed" in r.json()["error"]["message"]


def test_max_seed_accepted():
    r = client().post(
        "/cluster", json={"vectors": b64(blobs()), "k": 3, "seed": 2**32 - 1}, headers=AUTH
    )
    assert r.status_code == 200


def test_unexpected_error_is_json_500(monkeypatch):
    from emeans_server.api import cluster as cluster_api

    def boom(*a, **kw):
        raise RuntimeError("secret detail from request data")

    monkeypatch.setattr(cluster_api, "cluster", boom)
    c = TestClient(create_app(Settings(api_key="test-key")), raise_server_exceptions=False)
    r = c.post("/cluster", json={"vectors": b64(blobs()), "k": 3}, headers=AUTH)
    assert r.status_code == 500
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {
        "error": {"code": "internal_error", "message": "Internal server error (RuntimeError)"}
    }
    assert "secret detail" not in r.text
