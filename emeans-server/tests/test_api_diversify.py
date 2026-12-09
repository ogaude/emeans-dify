import json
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


def blobs(n_per=10, d=16):
    rng = np.random.default_rng(0)
    centers = np.eye(d, dtype=np.float32)[:3] * 3
    x = np.concatenate([c + 0.05 * rng.normal(size=(n_per, d)) for c in centers])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def query_near(x, blob=0, n_per=10):
    q = x[blob * n_per : (blob + 1) * n_per].mean(axis=0)
    return (q / np.linalg.norm(q)).astype(np.float32)


def body(x, q, **kw):
    return {"query": b64(q[None, :]), "vectors": b64(x), **kw}


def post(payload):
    return client().post("/diversify", json=payload, headers=AUTH)


def test_cluster_mode_picks_one_per_blob():
    x = blobs()
    q = query_near(x)
    r = post(body(x, q, top_n=3, method="cluster"))
    assert r.status_code == 200, r.text
    b = r.json()
    assert len(b["selected"]) == 3
    assert {i // 10 for i in b["selected"]} == {0, 1, 2}
    cos = x @ q
    assert b["selected"][0] == int(np.argmax(cos))
    assert b["relevance"] == pytest.approx([float(cos[i]) for i in b["selected"]], abs=1e-5)
    m = b["meta"]
    assert m["method_used"] == "cluster" and m["k_used"] == 3
    assert m["relevance_source"] == "cosine"
    assert m["versions"]["emeans_core"] == version("emeans-core")


def test_provided_scores_used():
    x = blobs()
    scores = [float(i) for i in range(30)]
    r = post(body(x, query_near(x), top_n=3, scores=scores))
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["meta"]["relevance_source"] == "provided"
    assert b["relevance"] == [scores[i] for i in b["selected"]]
    assert b["selected"][0] == 29


def test_fill_rule():
    x = blobs()
    r = post(body(x, query_near(x), top_n=4, k=2))
    assert r.status_code == 200, r.text
    b = r.json()
    assert len(b["selected"]) == 4 and b["meta"]["k_used"] == 2
    assert len(set(b["selected"])) == 4


def test_requires_key():
    x = blobs()
    r = client().post("/diversify", json=body(x, query_near(x), top_n=3))
    assert r.status_code == 401


def test_mmr_mode():
    x = blobs()
    r = post(body(x, query_near(x), top_n=3, method="mmr", **{"lambda": 0.5}))
    assert r.status_code == 200, r.text
    b = r.json()
    assert len(b["selected"]) == 3 and "labels" not in b
    assert b["meta"]["method_used"] == "mmr" and b["meta"]["k_used"] is None


def test_mmr_duplicates_collapse():
    eye = np.eye(4, dtype=np.float32)
    x = np.stack([eye[0], eye[0], eye[1], eye[2]])
    b = post(body(x, eye[0], top_n=2, method="mmr", scores=[1.0, 1.0, 0.8, 0.0])).json()
    assert 2 in b["selected"] and len(set(b["selected"])) == 2


def test_empty_input():
    q = np.eye(4, dtype=np.float32)[0]
    payload = {
        "query": b64(q[None, :]),
        "vectors": {"dtype": "float32", "shape": [0, 4], "data": ""},
        "top_n": 3,
    }
    r = post(payload)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["selected"] == [] and b["relevance"] == []
    assert b["meta"]["method_used"] == "none"


@pytest.mark.parametrize("method", ["cluster", "mmr"])
def test_single_doc(method):
    x = blobs()[:1]
    b = post(body(x, x[0], top_n=5, method=method)).json()
    assert b["selected"] == [0]


@pytest.mark.parametrize("top_n", [None, 0, 30, 99])
def test_top_n_returns_all_without_clustering(top_n, monkeypatch):
    from emeans_server.core import diversify as core

    def boom(*a, **kw):
        raise AssertionError("cluster must not run")

    monkeypatch.setattr(core, "cluster", boom)
    x = blobs()
    q = query_near(x)
    payload = body(x, q) if top_n is None else body(x, q, top_n=top_n)
    r = post(payload)
    assert r.status_code == 200, r.text
    b = r.json()
    assert len(b["selected"]) == 30 and b["meta"]["method_used"] == "all"
    cos = x @ q
    assert b["selected"][0] == int(np.argmax(cos))


def test_k_clamped_to_n():
    x = blobs()
    b = post(body(x, query_near(x), top_n=5, k=500)).json()
    assert b["meta"]["k_used"] == 30 and b["meta"]["k_requested"] == 500


def test_bad_query_shape():
    x = blobs()
    two = np.stack([query_near(x), query_near(x)])
    r = post({"query": b64(two), "vectors": b64(x), "top_n": 3})
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_query"
    r = post(body(x, np.ones(8, dtype=np.float32), top_n=3))
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_query"


def test_bad_scores():
    x = blobs()
    q = query_near(x)
    r = post(body(x, q, top_n=3, scores=[1.0, 2.0]))
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_scores"
    nan = ",".join(["NaN"] * 30)
    raw = json.dumps(body(x, q, top_n=3))[:-1] + f', "scores": [{nan}]}}'
    r = client().post(
        "/diversify", content=raw, headers={**AUTH, "content-type": "application/json"}
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] in ("bad_scores", "invalid_request")


@pytest.mark.parametrize("extra", [{"lambda": 1.5}, {"top_n": -1}, {"k": 0}])
def test_invalid_params(extra):
    x = blobs()
    payload = body(x, query_near(x), top_n=3)
    payload.update(extra)
    r = post(payload)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_mmr_too_many(monkeypatch):
    from emeans_server.api import diversify as api

    monkeypatch.setattr(api, "MMR_MAX_N", 10)
    x = blobs()
    r = post(body(x, query_near(x), top_n=3, method="mmr"))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "too_many_vectors_for_mmr"


def test_unexpected_error_is_json_500(monkeypatch):
    from emeans_server.core import diversify as core

    def boom(*a, **kw):
        raise RuntimeError("secret detail from request data")

    monkeypatch.setattr(core, "cluster", boom)
    c = TestClient(create_app(Settings(api_key="test-key")), raise_server_exceptions=False)
    x = blobs()
    r = c.post("/diversify", json=body(x, query_near(x), top_n=3), headers=AUTH)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "secret detail" not in r.text


def test_fill_round_robin_over_two_clusters():
    x = blobs()[:20]
    q = query_near(x)
    r = post(body(x, q, top_n=4, k=2, fill="round_robin"))
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["meta"]["fill_used"] == "round_robin"
    assert sorted(i // 10 for i in b["selected"]) == [0, 0, 1, 1]


def test_fill_used_default_mmr_all_and_invalid():
    x = blobs()
    q = query_near(x)
    assert post(body(x, q, top_n=3)).json()["meta"]["fill_used"] == "relevance"
    assert (
        post(body(x, q, top_n=3, method="mmr", fill="round_robin")).json()["meta"]["fill_used"]
        is None
    )
    assert post(body(x, q, top_n=30, fill="round_robin")).json()["meta"]["fill_used"] is None
    r = post(body(x, q, top_n=3, fill="zigzag"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
