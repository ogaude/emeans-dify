import sys
import types

import numpy as np
import pytest

import engines
import machine


def _unit_rows(n=500, d=32, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_engine_keys():
    assert engines.ENGINES == (
        "emeans_core_cpu",
        "lloyd_sklearn",
        "lloyd_faiss",
        "emeans_core_gpu_bf16c",
        "emeans_core_gpu_fp32",
    )


@pytest.mark.parametrize("name", ["emeans_cpu", "emeans_rocm_bf16c", "emeans_rocm_fp32"])
def test_v1_engine_keys_rejected(name):
    with pytest.raises(ValueError):
        engines.run_engine(name, _unit_rows(), 10, seed=1, params=engines.default_params())


def test_core_cpu_engine_result():
    x = _unit_rows()
    res = engines.run_engine("emeans_core_cpu", x, 10, seed=1, params=engines.default_params())
    c = res["centroids"]
    assert c.dtype == np.float32
    assert c.shape == (10, 32)
    assert res["iterations"] == 5
    assert res["train_s"] > 0
    ex = res["extras"]
    assert ex["unused_threshold"] == 0.1
    assert ex["backend"] == "cpu"
    assert ex["precision"] == "fp32"
    assert isinstance(ex["engine"], str)
    assert "assign_s" in ex


def test_core_cpu_engine_matches_sidecar_recipe():
    import emeans_core

    x = _unit_rows()
    res = engines.run_engine("emeans_core_cpu", x, 10, seed=7, params=engines.default_params())
    direct = emeans_core.fit(
        x,
        10,
        spherical=True,
        device="cpu",
        init="sample",
        nepochs=5,
        seed=7,
        unused_threshold=0.1,
    )
    assert np.array_equal(res["centroids"], np.asarray(direct.centroids, dtype=np.float32))


def _fake_gpu(
    monkeypatch,
    *,
    backend,
    precision,
    requested,
    engine="emeans-rocm 0.0.0",
    rung="rocm-triton",
    rocm_version="0.0.0",
):
    """A fake emeans_core.fit that returns `backend`/`precision` and checks the GPU arguments:
    the engine must ask for the GPU in the `requested` precision with no CPU fallback."""
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip="7.0.0-fake")
    torch.cuda = types.SimpleNamespace(
        reset_peak_memory_stats=lambda *a, **k: None,
        max_memory_allocated=lambda *a, **k: 123,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    import emeans_core

    def fake_fit(x, k, **kw):
        assert kw["device"] == "gpu"
        assert kw["cpu_fallback"] is False
        assert kw["precision"] == requested
        assert kw["spherical"] is True
        assert kw["init"] == "sample"
        assert kw["nepochs"] == engines.EMEANS_EPOCHS == 5
        assert kw["unused_threshold"] == engines.UNUSED_THRESHOLD == 0.1
        assert kw["seed"] == 1
        info = {
            "train_ns": 1_000_000,
            "transfer_ns": 2_000,
            "assign_ns": 3_000,
            "backend_detail": "gpu-triton" if backend == "gpu" else "cpu",
            "device_name": "Fake GPU",
            "rung": rung,
            "emeans_rocm_version": rocm_version,
            "memory_estimate_bytes": 456,
            "fallback_code": None if backend == "gpu" else "no_gpu",
        }
        if engine is not None:
            info["engine"] = engine
        return types.SimpleNamespace(
            centroids=np.zeros((k, x.shape[1]), dtype=np.float32),
            labels=np.zeros(len(x), dtype=np.int64),
            backend=backend,
            precision=precision,
            info=info,
        )

    monkeypatch.setattr(emeans_core, "fit", fake_fit)


def test_gpu_engine_rejects_precision_fallback(monkeypatch):
    _fake_gpu(monkeypatch, backend="gpu", precision="fp32", requested="bf16-centered")
    with pytest.raises(engines.GpuFallbackRefused, match="precision"):
        engines.run_engine(
            "emeans_core_gpu_bf16c", _unit_rows(), 10, seed=1, params=engines.default_params()
        )


def test_gpu_engine_rejects_cpu_backend(monkeypatch):
    _fake_gpu(monkeypatch, backend="cpu", precision="fp32", requested="fp32")
    with pytest.raises(engines.GpuFallbackRefused, match="backend"):
        engines.run_engine(
            "emeans_core_gpu_fp32", _unit_rows(), 10, seed=1, params=engines.default_params()
        )


def test_gpu_engine_extras_with_fake_fit(monkeypatch):
    _fake_gpu(monkeypatch, backend="gpu", precision="bf16-centered", requested="bf16-centered")
    res = engines.run_engine(
        "emeans_core_gpu_bf16c", _unit_rows(), 10, seed=1, params=engines.default_params()
    )
    ex = res["extras"]
    assert res["train_s"] == pytest.approx(1e-3)
    assert ex["gpu"] == "Fake GPU"
    assert ex["hip"] == "7.0.0-fake"
    assert ex["quantizer"] == "bf16_centered"
    assert ex["peak_mem_bytes"] == 123
    assert ex["h2d_s"] == pytest.approx(2e-6)
    assert ex["memory_estimate_bytes"] == 456
    assert ex["engine"] == "emeans-rocm 0.0.0"
    assert ex["rung"] == "rocm-triton"


def test_versions_name_core_and_rocm():
    v = machine.versions()
    assert isinstance(v["emeans-core"], str)
    # The key is always there; its value depends on the venv (None here, a version in a ROCm venv).
    assert "emeans-rocm" in v
    assert v["emeans-rocm"] is None or isinstance(v["emeans-rocm"], str)


def test_cell_records_refused_fallback_by_name(monkeypatch, capsys):
    import json

    import cell

    _fake_gpu(monkeypatch, backend="cpu", precision="fp32", requested="fp32")
    monkeypatch.setattr(cell, "_warmup", lambda spec, x: None)
    monkeypatch.setattr(cell.gen, "load_dataset", lambda name, n, d, seed: _unit_rows(n, d))
    spec = {"dataset": "synthetic", "engine": "emeans_core_gpu_fp32", "n": 200, "k": 10, "d": 32,
            "seed": 1, "rep": 0, "key": "t", "params": engines.default_params()}  # fmt: skip
    assert cell.main(["cell.py", json.dumps(spec)]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out == {"status": "error", "error": "GpuFallbackRefused"}


STOCK = "faiss.contrib.e_means (faiss 1.16.0)"


@pytest.mark.parametrize(
    "key,prec", [("emeans_core_gpu_bf16c", "bf16-centered"), ("emeans_core_gpu_fp32", "fp32")]
)
@pytest.mark.parametrize("rung", ["native-stock", "native"])
def test_gpu_keys_refuse_stock_engine(monkeypatch, key, prec, rung):
    _fake_gpu(
        monkeypatch, backend="gpu", precision=prec, requested=prec, engine=STOCK, rung=rung,
        rocm_version=None,
    )  # fmt: skip
    with pytest.raises(engines.GpuFallbackRefused, match="engine"):
        engines.run_engine(key, _unit_rows(), 10, seed=1, params=engines.default_params())


def test_gpu_key_refuses_missing_engine(monkeypatch):
    _fake_gpu(monkeypatch, backend="gpu", precision="fp32", requested="fp32", engine=None)
    with pytest.raises(engines.GpuFallbackRefused, match="engine"):
        engines.run_engine(
            "emeans_core_gpu_fp32", _unit_rows(), 10, seed=1, params=engines.default_params()
        )


@pytest.mark.parametrize("rung", ["native", "native-stock", None])
def test_gpu_key_refuses_rocm_engine_on_native_rung(monkeypatch, rung):
    _fake_gpu(
        monkeypatch, backend="gpu", precision="fp32", requested="fp32",
        engine="emeans-rocm 0.2.16", rung=rung, rocm_version="0.2.16",
    )  # fmt: skip
    with pytest.raises(engines.GpuFallbackRefused, match="rung"):
        engines.run_engine(
            "emeans_core_gpu_fp32", _unit_rows(), 10, seed=1, params=engines.default_params()
        )


def test_require_rocm_engine_accepts_core_labels():
    engines.require_rocm_engine({"engine": "emeans-rocm 0.2.16", "rung": "rocm-triton"})
    engines.require_rocm_engine({"engine": "emeans-rocm (source checkout)", "rung": "rocm-triton"})


@pytest.mark.parametrize(
    "engine",
    [
        "emeans-rocm 0.2.16",
        "emeans-rocm 0.2.16rc1",
        "emeans-rocm 0.2.16.dev0+g123",
        "emeans-rocm 1.0.post1",
        "emeans-rocm 1!0.3.0",
        "emeans-rocm (source checkout)",
    ],
)
def test_require_rocm_engine_accepts_pep440_labels(engine):
    engines.require_rocm_engine({"engine": engine, "rung": "rocm-triton"})


@pytest.mark.parametrize(
    "engine",
    [
        "emeans-rocm 1fork",
        "emeans-rocm !0.3.0",
        "emeans-rocm 1!",
        "emeans-rocm 0.2.16)",
        "emeans-rocm",
        "emeans-rocm ",
        None,
    ],
)
def test_require_rocm_engine_refuses_unanchored_labels(engine):
    with pytest.raises(engines.GpuFallbackRefused):
        engines.require_rocm_engine({"engine": engine, "rung": "rocm-triton"})


@pytest.mark.parametrize(
    "engine",
    [
        "emeans-rocm-fork 1.0",
        "emeans-rocmX",
        "emeans-rocm fork 1.0",
        "emeans-rocm",
        "emeans-rocm 0.2.16 extra",
    ],
)
def test_gpu_key_refuses_lookalike_engine(monkeypatch, engine):
    _fake_gpu(
        monkeypatch, backend="gpu", precision="fp32", requested="fp32", engine=engine,
        rung="rocm-triton", rocm_version=None,
    )  # fmt: skip
    with pytest.raises(engines.GpuFallbackRefused, match="engine"):
        engines.run_engine(
            "emeans_core_gpu_fp32", _unit_rows(), 10, seed=1, params=engines.default_params()
        )


def test_gpu_key_accepts_rocm_source_checkout_engine(monkeypatch):
    label = "emeans-rocm (source checkout)"
    _fake_gpu(
        monkeypatch, backend="gpu", precision="fp32", requested="fp32", engine=label,
        rung="rocm-triton", rocm_version=None,
    )  # fmt: skip
    res = engines.run_engine(
        "emeans_core_gpu_fp32", _unit_rows(), 10, seed=1, params=engines.default_params()
    )
    assert res["extras"]["engine"] == label


def test_cell_records_stock_engine_refusal(monkeypatch, capsys):
    import json

    import cell

    _fake_gpu(
        monkeypatch, backend="gpu", precision="fp32", requested="fp32", engine=STOCK,
        rung="native-stock", rocm_version=None,
    )  # fmt: skip
    monkeypatch.setattr(cell, "_warmup", lambda spec, x: None)
    monkeypatch.setattr(cell.gen, "load_dataset", lambda name, n, d, seed: _unit_rows(n, d))
    spec = {"dataset": "synthetic", "engine": "emeans_core_gpu_fp32", "n": 200, "k": 10, "d": 32,
            "seed": 1, "rep": 0, "key": "t", "params": engines.default_params()}  # fmt: skip
    assert cell.main(["cell.py", json.dumps(spec)]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out == {"status": "error", "error": "GpuFallbackRefused"}
