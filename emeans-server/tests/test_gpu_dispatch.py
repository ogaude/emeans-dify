import importlib.metadata
import logging
import sys

import emeans_core
import numpy as np
import pytest
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.app import create_app
from emeans_server.core import engine
from emeans_server.core.dedup import dedup_exact
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer k"}


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(engine, "probe_gpu_detail", lambda: ("rocm", "GPU available"))


def client(**kw) -> TestClient:
    kw.setdefault("gpu_min_n", 10)
    return TestClient(create_app(Settings(api_key="k", device="auto", **kw)))


def post_dedup(c, x, **body):
    return c.post("/dedup", json={"vectors": b64(x), "threshold": 0.9, **body}, headers=AUTH)


def fake_dedup(monkeypatch, behavior):
    calls = []

    def fake(x, threshold, block=1024, **kw):
        calls.append((x.shape[0], threshold))
        if isinstance(behavior, Exception):
            raise behavior
        kept, dropped = behavior(x, threshold, block)
        return kept, dropped, {"check_device": "gpu", "check_fallback_code": None}

    monkeypatch.setattr("emeans_server.api.dedup.dedup_exact_gpu_report", fake)
    return calls


def test_small_n_stays_cpu(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    m = post_dedup(client(gpu_min_n=100), clustered(50, 8, 5)).json()["meta"]
    assert m["backend"] == "cpu" and calls == []


def test_large_exact_uses_gpu(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    x = clustered(60, 8, 5, seed=2)
    b = post_dedup(client(), x, method="exact").json()
    assert b["meta"]["backend"] == "rocm" and calls == [(60, 0.9)]
    kept, dropped = dedup_exact(x, 0.9)
    assert b["kept"] == kept and len(b["dropped"]) == len(dropped)


def test_auto_method_uses_gpu_when_gated_in(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    m = post_dedup(client(), clustered(60, 8, 5)).json()["meta"]
    assert m["backend"] == "rocm" and len(calls) == 1


def test_gpu_error_falls_back_with_cooldown(clustered, rocm, monkeypatch, caplog):
    calls = fake_dedup(monkeypatch, RuntimeError("secret /dev/kfd detail"))
    x = clustered(60, 8, 5, seed=2)
    c = client()
    with caplog.at_level(logging.WARNING, logger="emeans_server"):
        b = post_dedup(c, x, method="exact").json()
    assert b["meta"]["backend"] == "cpu" and b["meta"]["fallback_reason"] == "gpu_error"
    assert b["kept"] == dedup_exact(x, 0.9)[0]
    assert "RuntimeError" in caplog.text and "secret" not in caplog.text
    m2 = post_dedup(c, x, method="exact").json()["meta"]
    assert m2["backend"] == "cpu" and "fallback_reason" not in m2
    assert len(calls) == 1


def test_vram_budget_falls_back_without_cooldown(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, emeans_core.GpuMemoryError("x", 2, 1))
    x = clustered(60, 8, 5)
    c = client()
    m = post_dedup(c, x, method="exact").json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    post_dedup(c, x, method="exact")
    assert len(calls) == 2


def test_hybrid_never_uses_gpu(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    m = post_dedup(client(), clustered(200, 8, 20), method="hybrid", block_cluster_size=5).json()[
        "meta"
    ]
    assert m["backend"] == "cpu" and calls == []


def test_cpu_device_never_uses_gpu(clustered, monkeypatch):
    calls = fake_dedup(monkeypatch, dedup_exact)
    c = TestClient(create_app(Settings(api_key="k", gpu_min_n=1)))
    assert post_dedup(c, clustered(60, 8, 5)).json()["meta"]["backend"] == "cpu"
    assert calls == []


def post_cluster(c, x, **body):
    return c.post("/cluster", json={"vectors": b64(x), **body}, headers=AUTH)


def assert_cpu_answer(body, x, k):
    """The response is the CPU answer: cluster() on the same rows and request defaults."""
    import base64

    import numpy as np

    from emeans_server.core.cluster import cluster

    want = cluster(x, k, seed=1234, nepochs=5, unused_threshold=0.1)
    assert np.array_equal(np.asarray(body["labels"], dtype=np.int64), want.labels)
    cent = np.frombuffer(base64.b64decode(body["centroids"]["data"]), dtype="<f4")
    assert np.array_equal(cent.reshape(want.centroids.shape), want.centroids)


def fake_cluster(monkeypatch, behavior=None):
    import dataclasses

    from emeans_server.core.cluster import cluster

    calls = []

    def fake(x, k, **kw):
        calls.append((x.shape[0], k, kw))
        if behavior is not None:
            raise behavior
        kw = {key: v for key, v in kw.items() if key != "vram_fraction"}
        res = cluster(x, k, **kw)
        return dataclasses.replace(res, quantizer="bf16_centered", engine="emeans-rocm 0.2.16")

    monkeypatch.setattr("emeans_server.api.cluster.cluster_gpu", fake)
    return calls


def test_cluster_k_equals_n_skips_gpu(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch)
    x = clustered(60, 8, 5)
    for body in ({"k": 60}, {"k": 500}, {"target_cluster_size": 1}):
        m = post_cluster(client(), x, **body).json()["meta"]
        assert m["backend"] == "cpu" and m["trained"] is False and m["engine"] == "none"
    assert calls == []


def test_cluster_uses_gpu_above_gate(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch)
    x = clustered(60, 8, 5)
    m = post_cluster(client(), x, k=5, seed=7, nepochs=3, unused_threshold=0.2).json()["meta"]
    assert m["backend"] == "rocm" and m["engine"] == "emeans-rocm 0.2.16"
    assert m["quantizer"] == "bf16_centered"
    assert calls == [
        (60, 5, {"seed": 7, "nepochs": 3, "unused_threshold": 0.2, "vram_fraction": 0.5})
    ]


def test_cluster_small_n_stays_cpu(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch)
    m = post_cluster(client(gpu_min_n=100), clustered(60, 8, 5), k=5).json()["meta"]
    assert m["backend"] == "cpu" and "quantizer" not in m and calls == []


def test_cluster_gpu_error_falls_back(clustered, rocm, monkeypatch):
    calls = fake_cluster(monkeypatch, RuntimeError("boom"))
    x = clustered(60, 8, 5)
    c = client()
    r = post_cluster(c, x, k=5)
    assert r.status_code == 200
    m = r.json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_error"
    assert m["engine"] == core_cpu_engine_label()
    assert_cpu_answer(r.json(), x, 5)
    post_cluster(c, x, k=5)
    assert len(calls) == 1


def test_cluster_gpu_rejects_k_ge_n_before_torch(monkeypatch):
    import sys

    import numpy as np

    from emeans_server.core.gpu import cluster_gpu

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="k < n"):
        cluster_gpu(np.zeros((5, 4), np.float32), 5)


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.OutOfMemoryError (matched by class name)."""


@pytest.mark.parametrize(
    "exc", [emeans_core.GpuMemoryError("x", 2, 1), OutOfMemoryError("HIP oom")]
)
def test_cluster_vram_pressure_falls_back_without_cooldown(clustered, rocm, monkeypatch, exc):
    calls = fake_cluster(monkeypatch, exc)
    x = clustered(60, 8, 5)
    c = client(gpu_vram_fraction=0.25)
    b = post_cluster(c, x, k=5).json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert m["engine"] == core_cpu_engine_label()
    assert_cpu_answer(b, x, 5)
    post_cluster(c, x, k=5)
    assert len(calls) == 2  # no cooldown: the GPU is tried again
    assert calls[0][2]["vram_fraction"] == 0.25


def test_dedup_oom_falls_back_without_cooldown(clustered, rocm, monkeypatch):
    calls = fake_dedup(monkeypatch, OutOfMemoryError("HIP oom"))
    x = clustered(60, 8, 5)
    c = client()
    m = post_dedup(c, x, method="exact").json()["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    post_dedup(c, x, method="exact")
    assert len(calls) == 2


def test_gpu_responses_report_gpu_stack_versions(clustered, rocm, monkeypatch):
    monkeypatch.setattr(
        "emeans_server.core.engine._version",
        lambda name: {"torch": "2.14.0+rocm10.1.0", "emeans-rocm": "0.2.11"}.get(name, "1"),
    )
    fake_dedup(monkeypatch, dedup_exact)
    fake_cluster(monkeypatch)
    c = client()
    x = clustered(60, 8, 5)
    for m in (
        post_dedup(c, x, method="exact").json()["meta"],
        post_cluster(c, x, k=5).json()["meta"],
    ):
        assert m["backend"] == "rocm"
        assert m["versions"]["torch"] == "2.14.0+rocm10.1.0"
        assert m["versions"]["emeans_rocm"] == "0.2.11"
    cpu = post_dedup(client(gpu_min_n=1000), x, method="exact").json()["meta"]
    assert cpu["backend"] == "cpu" and "torch" not in cpu["versions"]


class _Buffer:
    """Stands in for a GPU tensor: only its lifetime matters here."""


def _fake_torch(alive):
    """A torch stand-in whose empty_cache records which buffers are still referenced."""
    import types

    seen = []

    def empty_cache():
        seen.append(sum(ref() is not None for ref in alive))

    torch = types.SimpleNamespace(
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True))
        ),
        set_float32_matmul_precision=lambda _p: None,
        cuda=types.SimpleNamespace(
            mem_get_info=lambda: (1 << 40, 1 << 40), empty_cache=empty_cache
        ),
    )
    return torch, seen


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("which", ["dedup", "cluster"])
def test_gpu_buffers_released_before_empty_cache(monkeypatch, which, fails):
    """Every buffer and view of the work frame is gone when empty_cache runs (WR-01)."""
    import weakref

    from emeans_server.core import gpu

    alive = []

    def fit(x, k, **_kw):
        # emeans_core.fit holding a device buffer in its own frame, like impl above.
        buf = _Buffer()
        view = buf
        alive.append(weakref.ref(buf))
        if fails:
            raise RuntimeError("boom")
        assert view is buf
        return emeans_core.FitOutput(
            centroids=np.zeros((k, x.shape[1]), np.float32),
            labels=np.zeros(len(x), np.int64),
            backend="gpu",
            precision="bf16-centered",
            info={"train_ns": 0, "assign_ns": 0, "emeans_rocm_version": "0.2.16"},
            scores=np.zeros(len(x), np.float32),
        )

    def core_dedup(x, **_kw):
        # emeans_core.dedup holding a device buffer in its own frame.
        buf = _Buffer()
        view = buf
        alive.append(weakref.ref(buf))
        if fails:
            raise RuntimeError("boom")
        assert view is buf
        return emeans_core.DedupReport(
            kept=list(range(len(x))),
            drops=[],
            cluster_ids=[0] * len(x),
            num_clusters=1,
            backend="none",
            info={"exact": True, "check_device": "gpu"},
        )

    torch, seen = _fake_torch(alive)
    monkeypatch.setitem(sys.modules, "torch", torch)
    if which == "dedup":
        monkeypatch.setattr(emeans_core, "dedup", core_dedup)
    else:
        monkeypatch.setattr(emeans_core, "fit", fit)
    x = np.zeros((8, 4), np.float32)
    run = (
        (lambda: gpu.dedup_exact_gpu(x, 0.9))
        if which == "dedup"
        else (lambda: gpu.cluster_gpu(x, 2))
    )
    if fails:
        with pytest.raises(RuntimeError, match="boom") as info:
            run()
        assert info.value.__traceback__ is not None  # the caller still gets a traceback
    else:
        run()
    assert seen == [0]


# ---------- GPU clustering through emeans-core (fakes at the core boundary) ----------


def core_engine_label(rocm_version):
    """The `info["engine"]` string emeans-core reports for each kind of GPU fit."""
    if rocm_version is not None:
        return f"emeans-rocm {rocm_version}"
    return f"faiss.contrib.e_means (faiss {importlib.metadata.version('faiss-cpu')})"


def core_cpu_engine_label():
    """The `info["engine"]` string emeans-core reports for a CPU fit."""
    return f"faiss-cpu {importlib.metadata.version('faiss-cpu')} NumpyEmeans"


def fake_core_fit(
    monkeypatch,
    behavior=None,
    precision="bf16-centered",
    rocm_version="0.2.16",
    engine_info=None,
):
    """Replace emeans_core.fit for GPU calls only; CPU calls (the fallback) reach the real one.

    A GPU call returns a real FitOutput built from the CPU fit with the same arguments, or raises
    `behavior`. `engine_info`, when given, replaces the "engine" entry of the reported info.
    cluster_gpu imports torch, so a torch stand-in goes into sys.modules.
    """
    import sys

    import emeans_core

    real = emeans_core.fit
    calls = []
    torch, _seen = _fake_torch([])
    monkeypatch.setitem(sys.modules, "torch", torch)

    def fake(x, k, **kw):
        if kw.get("device") != "gpu":
            return real(x, k, **kw)
        calls.append((x.shape[0], k, kw))
        if behavior is not None:
            raise behavior
        out = real(
            x,
            k,
            spherical=True,
            device="cpu",
            init="sample",
            nepochs=kw["nepochs"],
            seed=kw["seed"],
            unused_threshold=kw["unused_threshold"],
        )
        info = {
            **out.info,
            "emeans_rocm_version": rocm_version,
            "rung": "rocm-triton",
            "engine": core_engine_label(rocm_version),
        }
        if engine_info is not None:
            info.pop("engine")
            info.update(engine_info)
        return emeans_core.FitOutput(
            centroids=out.centroids,
            labels=out.labels,
            backend="gpu",
            precision=precision,
            info=info,
            scores=out.scores,
        )

    monkeypatch.setattr(emeans_core, "fit", fake)
    return calls


def test_cluster_gpu_calls_core_with_planned_arguments(clustered, rocm, monkeypatch):
    import numpy as np

    from emeans_server.core.cluster import cluster

    calls = fake_core_fit(monkeypatch)
    x = clustered(60, 8, 5)
    c = client(gpu_vram_fraction=0.3)
    b = post_cluster(c, x, k=5, seed=7, nepochs=3, unused_threshold=0.2).json()
    assert calls == [
        (
            60,
            5,
            {
                "spherical": True,
                "device": "gpu",
                "init": "sample",
                "precision": "bf16-centered",
                "nepochs": 3,
                "seed": 7,
                "unused_threshold": 0.2,
                "cpu_fallback": False,
                "gpu_memory_strict": True,
                "gpu_memory_fraction": 0.3,
            },
        )
    ]
    m = b["meta"]
    assert m["backend"] == "rocm" and "fallback_reason" not in m
    assert m["engine"] == "emeans-rocm 0.2.16" and m["quantizer"] == "bf16_centered"
    want = cluster(x, 5, seed=7, nepochs=3, unused_threshold=0.2)
    assert np.array_equal(np.asarray(b["labels"], dtype=np.int64), want.labels)
    assert b["sizes"] == want.sizes.tolist()
    # Every other field keeps its name: the same keys as the CPU response, plus the GPU ones.
    cpu = post_cluster(client(gpu_min_n=1000), x, k=5, seed=7, nepochs=3, unused_threshold=0.2)
    cpu = cpu.json()
    assert b.keys() == cpu.keys()
    assert m.keys() - cpu["meta"].keys() == {"quantizer"}
    assert m["versions"].keys() - cpu["meta"]["versions"].keys() == {"torch", "emeans_rocm"}
    for key in ("trained", "spherical", "seed", "nepochs", "unused_threshold"):
        assert m[key] == cpu["meta"][key]
    assert b["k"] == cpu["k"] and b["centroids"]["shape"] == cpu["centroids"]["shape"]


@pytest.mark.parametrize("which", ["GpuMemoryError", "OutOfMemoryError"])
def test_cluster_core_vram_pressure_falls_back_without_cooldown(
    clustered, rocm, monkeypatch, which
):
    import emeans_core

    exc = emeans_core.GpuMemoryError("x", 2, 1) if which == "GpuMemoryError" else OutOfMemoryError()
    calls = fake_core_fit(monkeypatch, exc)
    x = clustered(60, 8, 5)
    c = client()
    b = post_cluster(c, x, k=5).json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert m["engine"] == core_cpu_engine_label() and "quantizer" not in m
    assert_cpu_answer(b, x, 5)
    post_cluster(c, x, k=5)
    assert len(calls) == 2  # no cooldown: the GPU is tried again


def test_cluster_core_error_falls_back_with_cooldown(clustered, rocm, monkeypatch, caplog):
    calls = fake_core_fit(monkeypatch, RuntimeError("secret /dev/kfd detail"))
    x = clustered(60, 8, 5)
    c = client()
    with caplog.at_level(logging.WARNING, logger="emeans_server"):
        b = post_cluster(c, x, k=5).json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_error"
    assert_cpu_answer(b, x, 5)
    assert "RuntimeError" in caplog.text and "secret" not in caplog.text
    b2 = post_cluster(c, x, k=5).json()
    assert b2["meta"]["backend"] == "cpu" and "fallback_reason" not in b2["meta"]
    assert_cpu_answer(b2, x, 5)
    assert len(calls) == 1  # cooldown: the second request does not try the GPU


def _core_default_gpu_label(monkeypatch, rocm, version):
    """Core's GPU engine label for a chosen default engine, read through the public backend_info.
    emeans-core has no public way to choose the default GPU engine without a GPU or an installed
    emeans-rocm, so the cached `default_engine` entry of the private `_backend._cache` (a
    `(is_rocm, version)` tuple that `_backend._default_engine` reads) is set here. This is the only
    place the sidecar tests touch a private emeans-core name: if a new pinned core moves or renames
    it, this helper fails first and the fix belongs here only. monkeypatch restores the cache."""
    from emeans_core import _backend

    monkeypatch.setitem(_backend._cache, "default_engine", (rocm, version))
    return emeans_core.backend_info(include_gpu=False)["gpu_engine"]


def test_core_stock_gpu_engine_label_format(monkeypatch):
    """The stock GPU engine label emeans-core reports, and core_engine_label (the string the fakes
    use) must both match it, so a change of format in a new pinned core fails here."""
    label = _core_default_gpu_label(monkeypatch, False, None)
    assert label == f"faiss.contrib.e_means (faiss {importlib.metadata.version('faiss-cpu')})"
    assert label == core_engine_label(None)


@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.2.16", "emeans-rocm 0.2.16"), (None, "emeans-rocm (source checkout)")],
)
def test_core_rocm_gpu_engine_label_format(monkeypatch, version, expected):
    """The emeans-rocm GPU engine label emeans-core reports, with and without dist metadata, and
    core_engine_label for the version case, so a format change in a new pinned core fails here."""
    label = _core_default_gpu_label(monkeypatch, True, version)
    assert label == expected
    if version is not None:
        assert label == core_engine_label(version)


def test_core_cpu_engine_label_format():
    """The CPU engine label emeans-core reports, and core_cpu_engine_label (what meta.engine must
    equal), match, so a change of format in a new pinned core fails here."""
    assert emeans_core.backend_info(include_gpu=False)["cpu_engine"] == core_cpu_engine_label()
    x = np.random.default_rng(1).standard_normal((40, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    out = emeans_core.fit(
        x, 3, device="cpu", spherical=True, init="sample", nepochs=1, seed=1, unused_threshold=0.1
    )
    assert out.info["engine"] == core_cpu_engine_label()


@pytest.mark.parametrize(
    ("rocm_version", "precision", "quantizer"),
    [("0.2.16", "bf16-centered", "bf16_centered"), (None, "fp32", "fp32")],
)
def test_cluster_meta_engine_equals_core_info_engine(
    clustered, rocm, monkeypatch, rocm_version, precision, quantizer
):
    fake_core_fit(monkeypatch, precision=precision, rocm_version=rocm_version)
    m = post_cluster(client(), clustered(60, 8, 5), k=5).json()["meta"]
    assert m["backend"] == "rocm"
    assert m["quantizer"] == quantizer
    assert m["engine"] == core_engine_label(rocm_version)


@pytest.mark.parametrize("engine_info", [{"engine": ""}, {"engine": None}, {}])
def test_cluster_meta_engine_null_when_core_label_empty(clustered, rocm, monkeypatch, engine_info):
    fake_core_fit(monkeypatch, engine_info=engine_info)
    m = post_cluster(client(), clustered(60, 8, 5), k=5).json()["meta"]
    assert m["backend"] == "rocm"
    assert m["engine"] is None


def test_cluster_k_equals_n_never_calls_core_gpu(clustered, rocm, monkeypatch):
    import numpy as np

    from emeans_server.core.gpu import cluster_gpu

    calls = fake_core_fit(monkeypatch)
    x = clustered(60, 8, 5)
    for body in ({"k": 60}, {"k": 500}, {"target_cluster_size": 1}):
        m = post_cluster(client(), x, **body).json()["meta"]
        assert m["backend"] == "cpu" and m["trained"] is False
    with pytest.raises(ValueError, match="k < n"):
        cluster_gpu(np.zeros((5, 4), np.float32), 5)
    assert calls == []


def test_gpu_module_imports_no_gpu_stack():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import sys
        import emeans_server.core.gpu
        import emeans_server.api.cluster
        bad = [m for m in ("torch", "emeans_rocm") if m in sys.modules]
        assert not bad, bad
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------- GPU exact dedup through emeans-core (fakes at the core boundary) ----------

SECRET = "secret /dev/kfd detail"


def fake_core_dedup(monkeypatch, behavior=None, info=None):
    """Replace emeans_core.dedup for GPU calls only; CPU calls (the fallback) reach the real one.

    A GPU call records its keywords and returns a real DedupReport built from the CPU exact check
    with the same threshold and block, with `info` (default: the check ran on the GPU), or raises
    `behavior`. dedup_exact_gpu_report imports torch, so a torch stand-in goes into sys.modules.
    """
    real = emeans_core.dedup
    calls = []
    torch, _seen = _fake_torch([])
    monkeypatch.setitem(sys.modules, "torch", torch)

    def fake(x, **kw):
        if kw.get("device") != "gpu":
            return real(x, **kw)
        calls.append(kw)
        if behavior is not None:
            raise behavior
        rep = real(
            x,
            threshold=kw["threshold"],
            exact=True,
            device="cpu",
            tie_break="index",
            block_size=kw["block_size"],
        )
        return emeans_core.DedupReport(
            kept=rep.kept,
            drops=rep.drops,
            cluster_ids=rep.cluster_ids,
            num_clusters=rep.num_clusters,
            backend=rep.backend,
            info={"exact": True, "check_device": "gpu"} if info is None else dict(info),
        )

    monkeypatch.setattr(emeans_core, "dedup", fake)
    return calls


def no_cpu_rerun(monkeypatch):
    """The route must return core's own result: a second CPU run would fail the request."""

    def fail(*_a, **_kw):
        raise AssertionError("the CPU check ran a second time")

    monkeypatch.setattr("emeans_server.api.dedup.dedup_exact", fail)


def test_exact_gpu_report_from_core(clustered, rocm, monkeypatch):
    monkeypatch.setattr(
        "emeans_server.core.engine._version",
        lambda name: {"torch": "2.14.0+rocm10.1.0", "emeans-rocm": "0.2.16"}.get(name, "1"),
    )
    calls = fake_core_dedup(monkeypatch)
    x = clustered(60, 8, 5, seed=2)
    c = client(gpu_vram_fraction=0.25)
    b = post_dedup(c, x, method="exact").json()
    m = b["meta"]
    assert m["backend"] == "rocm" and "fallback_reason" not in m
    assert m["versions"]["torch"] == "2.14.0+rocm10.1.0"
    assert m["versions"]["emeans_rocm"] == "0.2.16"
    kept, dropped = dedup_exact(x, 0.9)
    assert b["kept"] == kept
    assert {r["index"]: r["kept_index"] for r in b["dropped"]} == {
        j: v[0] for j, v in dropped.items()
    }
    assert len(calls) == 1
    assert calls[0]["gpu_memory_fraction"] == 0.25
    assert calls[0]["block_size"] == Settings(api_key="k").dedup_block
    # auto resolves to exact and takes the same GPU path
    assert post_dedup(c, x).json()["meta"]["backend"] == "rocm" and len(calls) == 2


@pytest.mark.parametrize("which", ["GpuMemoryError", "OutOfMemoryError"])
def test_exact_core_vram_pressure_falls_back_without_cooldown(clustered, rocm, monkeypatch, which):
    exc = emeans_core.GpuMemoryError("x", 2, 1) if which == "GpuMemoryError" else OutOfMemoryError()
    calls = fake_core_dedup(monkeypatch, exc)
    x = clustered(60, 8, 5, seed=2)
    c = client()
    b = post_dedup(c, x, method="exact").json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert "torch" not in m["versions"]
    assert b["kept"] == dedup_exact(x, 0.9)[0]
    post_dedup(c, x, method="exact")
    assert len(calls) == 2  # no cooldown: the GPU is tried again


def test_exact_core_error_falls_back_with_cooldown(clustered, rocm, monkeypatch, caplog):
    calls = fake_core_dedup(monkeypatch, RuntimeError(SECRET))
    x = clustered(60, 8, 5, seed=2)
    c = client()
    with caplog.at_level(logging.WARNING, logger="emeans_server"):
        b = post_dedup(c, x, method="exact").json()
    assert b["meta"]["backend"] == "cpu" and b["meta"]["fallback_reason"] == "gpu_error"
    assert b["kept"] == dedup_exact(x, 0.9)[0]
    assert "RuntimeError" in caplog.text and "secret" not in caplog.text
    m2 = post_dedup(c, x, method="exact").json()["meta"]
    assert m2["backend"] == "cpu" and "fallback_reason" not in m2
    assert len(calls) == 1  # cooldown: the second request does not try the GPU


@pytest.mark.parametrize("code", ["gpu_memory", "host_memory"])
def test_exact_core_cpu_redo_memory_maps_to_vram(clustered, rocm, monkeypatch, caplog, code):
    info = {
        "exact": True,
        "check_device": "cpu",
        "check_fallback_code": code,
        "check_fallback_reason": SECRET,
    }
    calls = fake_core_dedup(monkeypatch, info=info)
    x = clustered(60, 8, 5, seed=2)
    want = dedup_exact(x, 0.9)
    no_cpu_rerun(monkeypatch)
    c = client()
    with caplog.at_level(logging.WARNING, logger="emeans_server"):
        b = post_dedup(c, x, method="exact").json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_vram"
    assert "torch" not in m["versions"]
    assert b["kept"] == want[0]
    assert code in caplog.text and "secret" not in caplog.text
    post_dedup(c, x, method="exact")
    assert len(calls) == 2  # no cooldown


@pytest.mark.parametrize("code", ["gpu_error", "no_gpu", None, "something_new"])
def test_exact_core_cpu_redo_error_cools_down(clustered, rocm, monkeypatch, caplog, code):
    info = {"exact": True, "check_device": "cpu", "check_fallback_reason": SECRET}
    if code is not None:
        info["check_fallback_code"] = code
    calls = fake_core_dedup(monkeypatch, info=info)
    x = clustered(60, 8, 5, seed=2)
    want = dedup_exact(x, 0.9)
    no_cpu_rerun(monkeypatch)
    c = client()
    with caplog.at_level(logging.WARNING, logger="emeans_server"):
        b = post_dedup(c, x, method="exact").json()
    m = b["meta"]
    assert m["backend"] == "cpu" and m["fallback_reason"] == "gpu_error"
    assert b["kept"] == want[0]
    assert "secret" not in caplog.text
    if code is not None:
        assert code in caplog.text
    monkeypatch.undo()  # back to the real dedup_exact for the CPU request below
    m2 = post_dedup(c, x, method="exact").json()["meta"]
    assert m2["backend"] == "cpu" and "fallback_reason" not in m2
    assert len(calls) == 1  # cooldown: the second request does not try the GPU


def test_dedup_exact_gpu_report_core_arguments(monkeypatch):
    from emeans_server.core import gpu

    torch, _seen = _fake_torch([])
    monkeypatch.setitem(sys.modules, "torch", torch)
    calls = []

    def record(x, **kw):
        calls.append(kw)
        return emeans_core.DedupReport(
            kept=[0, 2],
            drops=[emeans_core.DuplicateDrop(index=1, score=1.0000001, kept_index=0)],
            cluster_ids=[0, 0, 0],
            num_clusters=1,
            backend="none",
            info={"exact": True, "check_device": "gpu"},
        )

    monkeypatch.setattr(emeans_core, "dedup", record)
    x = np.eye(3, 4, dtype=np.float32)
    kept, dropped, info = gpu.dedup_exact_gpu_report(x, 0.9, block=256, vram_fraction=0.3)
    assert calls == [
        {
            "threshold": 0.9,
            "exact": True,
            "device": "gpu",
            "tie_break": "index",
            "block_size": 256,
            "cpu_fallback": False,
            "gpu_memory_strict": True,
            "gpu_memory_fraction": 0.3,
        }
    ]
    assert kept == [0, 2] and dropped == {1: (0, 1.0)}
    assert info == {"check_device": "gpu", "check_fallback_code": None}
    assert gpu.dedup_exact_gpu(x, 0.9, block=256, vram_fraction=0.3) == (kept, dropped)


def test_dedup_exact_gpu_report_empty_before_torch(monkeypatch):
    from emeans_server.core import gpu

    monkeypatch.setitem(sys.modules, "torch", None)
    out = gpu.dedup_exact_gpu_report(np.zeros((0, 4), np.float32), 0.9)
    assert out == ([], {}, {"check_device": "gpu", "check_fallback_code": None})


def test_cpu_exact_dedup_imports_no_gpu_stack():
    import subprocess
    import textwrap

    code = textwrap.dedent(
        """
        import base64, sys
        import numpy as np
        from fastapi.testclient import TestClient
        import emeans_server.core.gpu
        from emeans_server.app import create_app
        from emeans_server.settings import Settings
        x = np.random.default_rng(0).normal(size=(40, 8)).astype('<f4')
        v = {"dtype": "float32", "shape": [40, 8], "data": base64.b64encode(x.tobytes()).decode()}
        c = TestClient(create_app(Settings(api_key="k")))
        h = {"Authorization": "Bearer k"}
        for method in ("exact", "auto"):
            r = c.post("/dedup", json={"vectors": v, "method": method}, headers=h)
            assert r.status_code == 200 and r.json()["meta"]["backend"] == "cpu"
        bad = [m for m in ("torch", "emeans_rocm") if m in sys.modules]
        assert not bad, bad
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)
