import numpy as np
import pytest
from conftest import b64
from pydantic import ValidationError

from emeans_server.errors import ApiError
from emeans_server.settings import Settings
from emeans_server.wire import VectorsIn, decode_vectors

S = Settings(api_key="k")


def test_round_trip_unit_norm():
    x = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)
    out = decode_vectors(VectorsIn(**b64(x)), S)
    assert out.dtype == np.float32 and out.shape == (5, 8)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert np.allclose(out, x / np.linalg.norm(x, axis=1, keepdims=True), atol=1e-6)


def test_dtype_rejected():
    d = b64(np.ones((1, 2), np.float32))
    d["dtype"] = "float64"
    with pytest.raises(ValidationError):
        VectorsIn(**d)


def test_bad_base64():
    d = b64(np.ones((1, 2), np.float32))
    d["data"] = "!" * 12
    with pytest.raises(ApiError) as e:
        decode_vectors(VectorsIn(**d), S)
    assert e.value.code == "bad_base64" and e.value.status == 422


def test_length_mismatch():
    d = b64(np.ones((2, 2), np.float32))
    d["shape"] = [3, 2]
    with pytest.raises(ApiError) as e:
        decode_vectors(VectorsIn(**d), S)
    assert e.value.code == "length_mismatch"


def _err(d, settings=S):
    with pytest.raises(ApiError) as e:
        decode_vectors(VectorsIn(**d), settings)
    return e.value


def test_zero_row_rejected_with_index():
    x = np.ones((8, 3), np.float32)
    x[5] = 0
    e = _err(b64(x))
    assert (e.status, e.code, e.index) == (422, "zero_norm", 5)


def test_nan_row_index():
    x = np.ones((20, 4), np.float32)
    x[17, 2] = np.nan
    e = _err(b64(x))
    assert (e.status, e.code, e.index) == (422, "nan_or_inf", 17)


def test_inf_row_index():
    x = np.ones((20, 4), np.float32)
    x[3, 0] = np.inf
    e = _err(b64(x))
    assert (e.code, e.index) == ("nan_or_inf", 3)


@pytest.mark.parametrize("shape", [[0, 8], [4, 0]])
def test_bad_shape(shape):
    d = {"dtype": "float32", "shape": shape, "data": ""}
    e = _err(d)
    assert (e.status, e.code) == (422, "bad_shape")


def test_too_many_vectors():
    s = Settings(api_key="k", max_vectors=10)
    e = _err(b64(np.ones((11, 2), np.float32)), s)
    assert (e.status, e.code) == (413, "too_many_vectors")


def test_dim_too_large():
    s = Settings(api_key="k", max_dim=16)
    e = _err(b64(np.ones((2, 17), np.float32)), s)
    assert (e.status, e.code) == (413, "dim_too_large")


def test_payload_too_large():
    s = Settings(api_key="k", max_body_bytes=100)
    e = _err(b64(np.ones((4, 8), np.float32)), s)
    assert (e.status, e.code) == (413, "payload_too_large")


def test_length_mismatch_before_decode(monkeypatch):
    import base64

    def boom(*a, **k):
        raise AssertionError("b64decode must not be called")

    monkeypatch.setattr(base64, "b64decode", boom)
    d = b64(np.ones((2, 2), np.float32))
    d["shape"] = [3, 2]
    e = _err(d)
    assert e.code == "length_mismatch"


def test_settings_key_required():
    with pytest.raises(ValueError, match="EMEANS_API_KEY"):
        Settings()
    assert Settings(auth_disabled=True).auth_disabled
    assert Settings(api_key="k").api_key == "k"


@pytest.mark.parametrize("scale", [3e19, 3.0e38, 1e-30, 1e-44])
def test_extreme_finite_rows_stay_unit_norm(scale):
    # WR-03: float32 squaring used to overflow (rows became all-zero) or underflow
    # (valid rows were rejected as zero_norm).
    x = np.full((2, 16), scale, dtype=np.float32)
    x[1, 0] = -scale
    out = decode_vectors(VectorsIn(**b64(x)), S)
    assert np.isfinite(out).all()
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert np.allclose(out[0], 0.25, atol=1e-6)


def test_zero_row_index_across_norm_blocks(monkeypatch):
    from emeans_server import wire

    monkeypatch.setattr(wire, "_NORM_BLOCK_ELEMS", 8)
    x = np.ones((10, 4), np.float32)
    x[7] = 0
    with pytest.raises(ApiError) as e:
        decode_vectors(VectorsIn(**b64(x)), S)
    assert e.value.code == "zero_norm" and e.value.index == 7


def test_large_identical_rows_are_deduped():
    from fastapi.testclient import TestClient

    from emeans_server.app import create_app

    x = np.full((2, 8), 3e19, dtype=np.float32)
    r = TestClient(create_app(Settings(api_key="k"))).post(
        "/dedup", json={"vectors": b64(x)}, headers={"Authorization": "Bearer k"}
    )
    assert r.status_code == 200
    assert r.json()["kept"] == [0]
