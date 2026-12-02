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


def fake_torch(exc):
    class Cuda:
        @staticmethod
        def is_available():
            raise exc

    class T:
        cuda = Cuda

    return T


@pytest.mark.parametrize("exc", [ImportError("x"), RuntimeError("x"), FakeHipError("x")])
def test_failing_probe_falls_back_to_cpu(monkeypatch, exc):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(exc))
    assert select_backend(1000, auto()) == "cpu"


def test_torch_import_error_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert select_backend(1000, auto()) == "cpu"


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


def test_health_reports_probe_failure_class_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(FakeHipError("secret detail /dev/kfd")))
    r = TestClient(create_app(auto())).get("/health", headers=H)
    assert r.json()["gpu"] == {"enabled": False, "reason": "probe failed: FakeHipError"}
    assert "secret detail" not in r.text
    assert r.json()["backend"] == "cpu"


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


def _fake_torch_hip(hip):
    class Cuda:
        @staticmethod
        def is_available():
            return True

    class Version:
        pass

    Version.hip = hip

    class T:
        cuda = Cuda
        version = Version

    return T


@pytest.mark.parametrize(("hip", "want"), [("7.0", "rocm"), (None, "cuda")])
def test_probe_names_rocm_or_cuda(monkeypatch, hip, want):
    import types

    monkeypatch.setitem(sys.modules, "torch", _fake_torch_hip(hip))
    monkeypatch.setitem(sys.modules, "emeans_rocm", types.ModuleType("emeans_rocm"))
    assert engine.probe_gpu_detail() == (want, "GPU available")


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
