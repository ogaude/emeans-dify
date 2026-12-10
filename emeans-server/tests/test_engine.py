import importlib.util
import subprocess
import sys
import textwrap

import pytest
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.core import engine
from emeans_server.core.engine import select_backend
from emeans_server.settings import Settings

H = {"Authorization": "Bearer k"}


class FakeHipError(Exception):
    pass


def auto() -> Settings:
    return Settings(api_key="k", device="auto", gpu_min_n=10)


def core_info(gpu: bool, rocm_usable: bool) -> dict:
    return {
        "cpu_engine": "faiss",
        "gpu_available": gpu,
        "gpu_problem": None if gpu else "secret /dev/kfd HIP_VISIBLE_DEVICES=9",
        "gpu_device": "Fake GPU" if gpu else None,
        "gpu_engine": "emeans_rocm" if rocm_usable else None,
        "emeans_rocm_usable": rocm_usable,
        "emeans_rocm_supported": ">=0.2.12",
        "gpu_threshold": 1e6,
    }


def fake_core(monkeypatch, *, gpu=True, rocm_usable=True, is_rocm=True, exc=None):
    import types

    import emeans_core

    def backend_info(*, include_gpu=True):
        assert include_gpu is True
        if exc is not None:
            raise exc
        return core_info(gpu, rocm_usable)

    def no_run(*a, **k):
        raise AssertionError("the probe must not run anything")

    monkeypatch.setattr(emeans_core, "backend_info", backend_info)
    monkeypatch.setattr(
        emeans_core, "detect_environment", lambda: types.SimpleNamespace(is_rocm=is_rocm)
    )
    monkeypatch.setattr(emeans_core, "fit", no_run)
    monkeypatch.setattr(emeans_core, "select_backend", no_run)


def test_probe_no_gpu(monkeypatch):
    fake_core(monkeypatch, gpu=False, rocm_usable=False)
    assert engine.probe_gpu_detail() == (None, "no GPU available")


def test_probe_gpu_without_usable_emeans_rocm(monkeypatch):
    fake_core(monkeypatch, gpu=True, rocm_usable=False)
    assert engine.probe_gpu_detail() == (None, "emeans-rocm not usable")
    assert select_backend(1000, auto()) == "cpu"


@pytest.mark.parametrize(("is_rocm", "want"), [(True, "rocm"), (False, "cuda")])
def test_probe_names_rocm_or_cuda(monkeypatch, is_rocm, want):
    fake_core(monkeypatch, is_rocm=is_rocm)
    assert engine.probe_gpu_detail() == (want, "GPU available")
    assert select_backend(1000, auto()) == want


@pytest.mark.parametrize("exc", [ImportError("x"), RuntimeError("x"), FakeHipError("x")])
def test_failing_probe_falls_back_to_cpu(monkeypatch, exc):
    fake_core(monkeypatch, exc=exc)
    assert select_backend(1000, auto()) == "cpu"


def test_probe_never_forwards_gpu_problem(monkeypatch):
    fake_core(monkeypatch, gpu=False, rocm_usable=False)
    r = TestClient(create_app(auto())).get("/health", headers=H)
    assert r.json()["gpu"] == {"enabled": False, "reason": "no GPU available"}
    assert "secret" not in r.text


def test_health_reports_probe_failure_class_only(monkeypatch):
    fake_core(monkeypatch, exc=FakeHipError("secret /dev/kfd"))
    r = TestClient(create_app(auto())).get("/health", headers=H)
    assert r.json()["gpu"] == {"enabled": False, "reason": "probe failed: FakeHipError"}
    assert "secret" not in r.text
    assert r.json()["backend"] == "cpu"


def test_health_reports_emeans_rocm_not_usable(monkeypatch):
    fake_core(monkeypatch, gpu=True, rocm_usable=False)
    j = TestClient(create_app(auto())).get("/health", headers=H).json()
    assert j["gpu"] == {"enabled": False, "reason": "emeans-rocm not usable"}
    assert j["backend"] == "cpu"


def test_device_cpu_never_calls_backend_info(monkeypatch):
    import emeans_core

    def boom(*a, **k):
        raise AssertionError("backend_info must not run with EMEANS_DEVICE=cpu")

    monkeypatch.setattr(emeans_core, "backend_info", boom)
    monkeypatch.setattr(emeans_core, "detect_environment", boom)
    s = Settings(api_key="k", device="cpu", gpu_min_n=1)
    assert select_backend(10**6, s) == "cpu"
    j = TestClient(create_app(s)).get("/health", headers=H).json()
    assert j["gpu"] == {"enabled": False, "reason": "EMEANS_DEVICE=cpu"}


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None, reason="needs an environment without torch"
)
def test_real_backend_info_without_torch_reports_no_gpu():
    assert engine.probe_gpu_detail() == (None, "no GPU available")
    j = TestClient(create_app(auto())).get("/health", headers=H).json()
    assert j["gpu"] == {"enabled": False, "reason": "no GPU available"}
    assert j["backend"] == "cpu"


def test_small_n_stays_cpu_large_n_uses_probe(monkeypatch):
    monkeypatch.setattr(engine, "probe_gpu_detail", lambda: ("rocm", "GPU available"))
    assert select_backend(9, auto()) == "cpu"
    assert select_backend(10, auto()) == "rocm"


def test_device_cpu_never_probes(monkeypatch):
    def boom():
        raise AssertionError("probe must not run")

    monkeypatch.setattr(engine, "probe_gpu", boom)
    monkeypatch.setattr(engine, "cached_probe", boom)
    monkeypatch.setattr(engine, "probe_gpu_detail", boom)
    s = Settings(api_key="k", device="cpu", gpu_min_n=1)
    assert select_backend(10**6, s) == "cpu"
    r = TestClient(create_app(s)).get("/health", headers=H)
    assert r.status_code == 200


def test_health_gpu_block_default():
    g = TestClient(create_app(Settings(api_key="k"))).get("/health", headers=H).json()["gpu"]
    assert g == {"enabled": False, "reason": "EMEANS_DEVICE=cpu"}


def test_cpu_path_never_imports_torch():
    code = textwrap.dedent(
        """
        import base64, sys
        import numpy as np
        from fastapi.testclient import TestClient
        from emeans_server.app import create_app
        from emeans_server.settings import Settings
        x = np.random.default_rng(0).normal(size=(20, 8)).astype('<f4')
        v = {"dtype": "float32", "shape": [20, 8], "data": base64.b64encode(x.tobytes()).decode()}
        c = TestClient(create_app(Settings(api_key="k")))
        h = {"Authorization": "Bearer k"}
        assert c.get("/health", headers=h).status_code == 200
        assert c.post("/dedup", json={"vectors": v}, headers=h).status_code == 200
        assert c.post("/cluster", json={"vectors": v, "k": 3}, headers=h).status_code == 200
        assert "torch" not in sys.modules and "emeans_rocm" not in sys.modules
        print("OK")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout


def test_gpu_min_n_default_and_validation():
    import pytest
    from pydantic import ValidationError

    from emeans_server.settings import Settings

    s = Settings(api_key="k")
    assert s.gpu_min_n == 20000 and s.gpu_min_n <= s.max_vectors
    with pytest.raises(ValidationError) as e:
        Settings(api_key="k", device="auto", max_vectors=1000)
    assert "EMEANS_GPU_MIN_N" in str(e.value) and "EMEANS_MAX_VECTORS" in str(e.value)
    Settings(api_key="k", device="auto", max_vectors=1000, gpu_min_n=1000)
    Settings(api_key="k", max_vectors=10)


def test_health_reports_rocm_independent_of_n(monkeypatch):
    calls = []

    def probe():
        calls.append(1)
        return ("rocm", "GPU available")

    monkeypatch.setattr(engine, "probe_gpu_detail", probe)
    c = TestClient(create_app(Settings(api_key="k", device="auto")))
    for _ in range(3):
        j = c.get("/health", headers=H).json()
        assert j["backend"] == "rocm" and j["gpu"]["enabled"] is True
    assert len(calls) == 1


def test_health_cpu_device_reports_cpu():
    j = TestClient(create_app(Settings(api_key="k"))).get("/health", headers=H).json()
    assert j["backend"] == "cpu" and j["gpu"]["reason"] == "EMEANS_DEVICE=cpu"


def test_gpu_failure_cooldown(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(engine.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(engine, "probe_gpu_detail", lambda: ("rocm", "GPU available"))
    s = Settings(api_key="k", device="auto", gpu_min_n=10, gpu_cooldown_s=60)
    assert select_backend(100, s) == "rocm"
    engine.mark_gpu_failed(s)
    assert select_backend(100, s) == "cpu"
    assert engine.gpu_status(s) == (False, "cooldown after GPU error")
    assert engine.health_backend(s) == "cpu"
    clock[0] += 61
    assert select_backend(100, s) == "rocm"


@pytest.mark.parametrize(
    ("raw", "want"), [("CPU", "cpu"), (" cpu ", "cpu"), ("Cpu", "cpu"), ("AUTO", "auto")]
)
def test_device_is_normalised(raw, want, monkeypatch):
    monkeypatch.setenv("EMEANS_DEVICE", raw)
    assert Settings(api_key="k", gpu_min_n=1).device == want


@pytest.mark.parametrize("raw", ["off", "none", "gpu", "rocm", "", "cpux"])
def test_unknown_device_fails_at_startup(raw, monkeypatch):
    from pydantic import ValidationError

    monkeypatch.setenv("EMEANS_DEVICE", raw)
    with pytest.raises(ValidationError) as e:
        Settings(api_key="k")
    assert "EMEANS_DEVICE must be 'cpu' or 'auto'" in str(e.value)


def _cpu_cluster_without_engine(monkeypatch, engine_info):
    import dataclasses

    import emeans_core
    import numpy as np

    from emeans_server.core.cluster import cluster

    real = emeans_core.fit

    def fit_without_engine(*args, **kwargs):
        out = real(*args, **kwargs)
        info = {key: val for key, val in out.info.items() if key != "engine"}
        info.update(engine_info)
        return dataclasses.replace(out, info=info)

    monkeypatch.setattr(emeans_core, "fit", fit_without_engine)

    def no_backend_info(*args, **kwargs):
        raise AssertionError("a CPU fit must not call emeans_core.backend_info")

    monkeypatch.setattr(emeans_core, "backend_info", no_backend_info)
    x = np.random.default_rng(0).standard_normal((60, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return cluster(x, 4, seed=1, nepochs=2, unused_threshold=0.1)


@pytest.mark.parametrize("engine_info", [{}, {"engine": ""}, {"engine": None}])
def test_cpu_cluster_engine_falls_back_to_cpu_label(monkeypatch, engine_info):
    import importlib.metadata

    import emeans_core

    expected = emeans_core.backend_info(include_gpu=False)["cpu_engine"]
    res = _cpu_cluster_without_engine(monkeypatch, engine_info)
    assert res.trained
    assert res.engine == expected
    assert res.engine == f"faiss-cpu {importlib.metadata.version('faiss-cpu')} NumpyEmeans"


def test_cpu_cluster_engine_fallback_without_faiss_metadata(monkeypatch):
    import importlib.metadata

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    res = _cpu_cluster_without_engine(monkeypatch, {})
    assert res.engine == "faiss-cpu ? NumpyEmeans"
