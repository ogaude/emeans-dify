import base64
import os

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("EMEANS_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _reset_gpu_probe():
    import emeans_core

    from emeans_server.core import engine

    engine.reset_probe_cache()
    emeans_core.reset_backend_cache()
    yield
    engine.reset_probe_cache()
    emeans_core.reset_backend_cache()


@pytest.fixture
def clustered():
    def make(n: int, d: int, k: int, seed: int = 0, noise: float = 0.05) -> np.ndarray:
        rng = np.random.default_rng(seed)
        centers = rng.normal(size=(k, d))
        x = centers[rng.integers(0, k, size=n)] + noise * rng.normal(size=(n, d))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x.astype(np.float32)

    return make


def b64(x: np.ndarray) -> dict:
    x = np.ascontiguousarray(x, dtype="<f4")
    return {
        "dtype": "float32",
        "shape": [int(x.shape[0]), int(x.shape[1])],
        "data": base64.b64encode(x.tobytes()).decode("ascii"),
    }
