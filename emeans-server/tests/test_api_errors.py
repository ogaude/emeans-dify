import numpy as np
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer test-key"}


def client(**kw) -> TestClient:
    return TestClient(create_app(Settings(api_key="test-key", **kw)))


def assert_envelope(r):
    body = r.json()
    assert set(body) == {"error"}
    assert "code" in body["error"] and "message" in body["error"]
    return body["error"]


def test_nan_row_422_with_index():
    x = np.ones((20, 4), np.float32)
    x[17, 1] = np.nan
    r = client().post("/dedup", json={"vectors": b64(x)}, headers=AUTH)
    assert r.status_code == 422
    e = assert_envelope(r)
    assert e["code"] == "nan_or_inf" and e["index"] == 17


def test_too_many_vectors_413():
    r = client(max_vectors=10).post(
        "/dedup", json={"vectors": b64(np.ones((11, 2), np.float32))}, headers=AUTH
    )
    assert r.status_code == 413
    assert assert_envelope(r)["code"] == "too_many_vectors"


def test_content_length_over_limit_413():
    c = client(max_body_bytes=1024)
    r = c.post("/dedup", json={"vectors": b64(np.ones((40, 8), np.float32))}, headers=AUTH)
    assert r.status_code == 413
    assert assert_envelope(r)["code"] == "body_too_large"


def test_chunked_over_limit_413():
    c = client(max_body_bytes=1024)

    def gen():
        for _ in range(10):
            yield b"x" * 500

    r = c.post("/dedup", content=gen(), headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 413
    assert assert_envelope(r)["code"] == "body_too_large"


def test_livez_unaffected_by_limit():
    assert client(max_body_bytes=10).get("/livez").status_code == 200


def test_missing_vectors_422_envelope():
    r = client().post("/dedup", json={}, headers=AUTH)
    assert r.status_code == 422
    assert assert_envelope(r)["code"] == "invalid_request"


def test_bad_threshold_message_has_no_data():
    secret = "SECRETDATA" * 3
    v = {"dtype": "float32", "shape": [1, 1], "data": secret}
    r = client().post("/dedup", json={"vectors": v, "threshold": 1.5}, headers=AUTH)
    assert r.status_code == 422
    e = assert_envelope(r)
    assert e["code"] == "invalid_request"
    assert secret not in r.text
