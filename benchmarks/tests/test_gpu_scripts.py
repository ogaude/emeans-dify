"""CPU-only tests of gpu_dedup.py and gpu_recall.py: torch is a fake module that records calls."""

import json
import sys
import types

import numpy as np
import pytest

import gpu_dedup
import gpu_recall

# make_low_contrast needs at least 15 blocking clusters (it picks among the 3rd to 13th nearest
# other clusters), so the smallest corpus that generates is about 750 rows at cluster size 50.
BASE = 1000


class FakeTorch(types.ModuleType):
    """A torch stand-in: every cuda call is recorded, nothing touches a device."""

    def __init__(self):
        super().__init__("torch")
        self.calls: list[str] = []
        self.__version__ = "0.0.0-fake"
        self.version = types.SimpleNamespace(hip="7.0.0-fake")
        rec = self.calls

        def _f(name, value=None):
            def call(*a, **k):
                rec.append(name)
                return value

            return call

        self.cuda = types.SimpleNamespace(
            is_available=_f("is_available", True),
            synchronize=_f("synchronize"),
            reset_peak_memory_stats=_f("reset_peak_memory_stats"),
            max_memory_allocated=_f("max_memory_allocated", 111),
            max_memory_reserved=_f("max_memory_reserved", 222),
            empty_cache=_f("empty_cache"),
            get_device_name=_f("get_device_name", "Fake GPU"),
        )


@pytest.fixture
def fake_torch(monkeypatch):
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _names(path):
    return sorted(p.name for p in path.iterdir())


# --- gpu_dedup.py ---------------------------------------------------------------------------


@pytest.fixture
def dedup_cpu_run(tmp_path):
    cache = tmp_path / "cache"
    out = tmp_path / "dedup_cpu.jsonl"
    args = ["--side", "cpu", "--sizes", "200,600", "--dims", "16", "--hybrid-min-n", "500"]
    assert gpu_dedup.main([*args, "--cache", str(cache), "--out", str(out)]) == 0
    return cache, out


def test_dedup_cpu_side_records_and_cache(dedup_cpu_run):
    cache, out = dedup_cpu_run
    recs = _records(out)
    assert [(r["n"], r["d"]) for r in recs] == [(200, 16), (600, 16)]
    for r in recs:
        assert r["kind"] == "dedup_cpu"
        assert r["cpu_exact_s"] > 0
        assert r["cpu_drops"] > 0
        assert len(r["data_sha256"]) == 64
        assert len(r["decisions_sha256"]) == 64
        assert r["versions"]["emeans-core"]
        assert "machine" in r
    assert recs[0]["hybrid"] is None
    hyb = recs[1]["hybrid"]
    assert hyb["s"] > 0
    assert hyb["k"] == 12
    assert hyb["neighbours"] == 16
    assert hyb["cluster_size"] == 50
    assert hyb["drops"] > 0
    assert 0.0 <= hyb["recall"] <= 1.0
    assert hyb["false_drops"] == 0
    assert _names(cache) == [
        "data-200-16.npy",
        "data-600-16.npy",
        "decisions-200-16.npz",
        "decisions-600-16.npz",
    ]
    dec = np.load(cache / "decisions-600-16.npz")
    assert sorted(dec.files) == ["dropped", "kept", "rep", "sim"]
    assert len(dec["dropped"]) == recs[1]["cpu_drops"]


def _patch_gpu_report(monkeypatch, check_device="gpu"):
    from emeans_server.core import gpu
    from emeans_server.core.dedup import dedup_exact

    def fake(x, threshold, block=1024, *, vram_fraction=0.5):
        kept, dropped = dedup_exact(x, threshold, block)
        return kept, dropped, {"check_device": check_device, "check_fallback_code": None}

    monkeypatch.setattr(gpu, "dedup_exact_gpu_report", fake)


def test_dedup_gpu_side_compares_with_cpu_decisions(dedup_cpu_run, tmp_path, fake_torch,
                                                    monkeypatch):  # fmt: skip
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch)
    out = tmp_path / "gpu_dedup.jsonl"
    args = ["--side", "gpu", "--sizes", "200,600", "--dims", "16", "--cpu-ref", str(cpu_out)]
    assert gpu_dedup.main([*args, "--cache", str(cache), "--out", str(out)]) == 0
    cpu = {(r["n"], r["d"]): r for r in _records(cpu_out)}
    recs = _records(out)
    assert len(recs) == 2
    for r in recs:
        c = cpu[(r["n"], r["d"])]
        assert r["identical_kept"] is True
        assert r["identical_dropped"] is True
        assert r["differing_rows"] == 0
        assert r["cpu_exact_s"] == c["cpu_exact_s"]
        assert r["cpu_drops"] == c["cpu_drops"] == r["gpu_drops"]
        assert r["cpu_from"] == cpu_out.name  # outside benchmarks/: the file name only
        assert r["check_devices"] == ["gpu"]
        assert r["gpu_peak_allocated_bytes"] == 111
        assert r["gpu_peak_reserved_bytes"] == 222
        assert r["versions"]["gpu"] == "Fake GPU"
        assert r["versions"]["hip"] == "7.0.0-fake"
        assert "gpu_exact_s" in r and "speedup" in r
    assert "reset_peak_memory_stats" in fake_torch.calls


def _gpu_args(cpu_out, cache, out):
    return ["--side", "gpu", "--sizes", "200,600", "--dims", "16", "--cpu-ref", str(cpu_out),
            "--cache", str(cache), "--out", str(out)]  # fmt: skip


def test_dedup_gpu_side_missing_record(dedup_cpu_run, tmp_path, fake_torch, monkeypatch):
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch)
    lines = cpu_out.read_text().splitlines()
    cpu_out.write_text(lines[0] + "\n")
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 2
    assert fake_torch.calls == []
    assert not out.exists()


@pytest.mark.parametrize("name", ["data-600-16.npy", "decisions-200-16.npz"])
def test_dedup_gpu_side_missing_cache_file(dedup_cpu_run, tmp_path, fake_torch, monkeypatch,
                                           name):  # fmt: skip
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch)
    (cache / name).unlink()
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 2
    assert fake_torch.calls == []
    assert not out.exists()


def test_dedup_gpu_side_sha_mismatch(dedup_cpu_run, tmp_path, fake_torch, monkeypatch, capsys):
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch)
    x = np.load(cache / "data-200-16.npy")
    x[0, 0] += 1.0
    np.save(cache / "data-200-16.npy", x)
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 2
    assert "sha256" in capsys.readouterr().err
    assert fake_torch.calls == []
    assert not out.exists()


def test_dedup_gpu_side_refuses_cpu_check(dedup_cpu_run, tmp_path, fake_torch, monkeypatch,
                                          capsys):  # fmt: skip
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch, check_device="cpu")
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 3
    assert "not the GPU" in capsys.readouterr().err
    assert not out.exists()


def test_dedup_gpu_side_refuses_cpu_check_in_cell(dedup_cpu_run, tmp_path, fake_torch,
                                                  monkeypatch):  # fmt: skip
    """The warm-up ran on the GPU, a timed cell fell back: no record for that cell."""
    cache, cpu_out = dedup_cpu_run
    from emeans_server.core import gpu
    from emeans_server.core.dedup import dedup_exact

    def fake(x, threshold, block=1024, *, vram_fraction=0.5):
        kept, dropped = dedup_exact(x, threshold, block)
        dev = "cpu" if len(x) == 600 else "gpu"
        return kept, dropped, {"check_device": dev, "check_fallback_code": None}

    monkeypatch.setattr(gpu, "dedup_exact_gpu_report", fake)
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 3
    assert [r["n"] for r in _records(out)] == [200]


def test_dedup_gpu_side_stale_decisions(dedup_cpu_run, tmp_path, fake_torch, monkeypatch, capsys):
    """Decisions left by another CPU run (same data) do not match the record: refused."""
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch)
    path = cache / "decisions-200-16.npz"
    kept, dropped = gpu_dedup._load_decisions(path)
    dropped.pop(next(iter(dropped)))
    gpu_dedup._save_decisions(path, kept, dropped)
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 2
    assert "decisions-200-16.npz sha256 differs" in capsys.readouterr().err
    assert fake_torch.calls == []
    assert not out.exists()


def test_dedup_gpu_side_refuses_record_without_decisions_sha(dedup_cpu_run, tmp_path, fake_torch,
                                                             monkeypatch):  # fmt: skip
    cache, cpu_out = dedup_cpu_run
    _patch_gpu_report(monkeypatch)
    recs = _records(cpu_out)
    for r in recs:
        del r["decisions_sha256"]
    cpu_out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = tmp_path / "g.jsonl"
    assert gpu_dedup.main(_gpu_args(cpu_out, cache, out)) == 2
    assert fake_torch.calls == []


@pytest.mark.parametrize("mod", [gpu_dedup, gpu_recall])
def test_append_after_truncated_line_keeps_both_records(tmp_path, mod):
    out = tmp_path / "o.jsonl"
    out.write_text('{"n": 1}\n{"n": 2, "d"')
    mod._append(out, {"n": 3})
    lines = out.read_text().splitlines()
    assert lines == ['{"n": 1}', '{"n": 2, "d"', '{"n": 3}']


@pytest.mark.parametrize("mod", [gpu_dedup, gpu_recall])
def test_atomic_write_syncs_and_cleans_up(tmp_path, mod, monkeypatch):
    synced = []
    real_fsync = gpu_dedup.os.fsync
    monkeypatch.setattr(mod.os, "fsync", lambda fd: synced.append(fd) or real_fsync(fd))
    path = tmp_path / "f.bin"
    mod._atomic_write(path, lambda fh: fh.write(b"ok"))
    assert path.read_bytes() == b"ok"
    assert len(synced) == 1

    def boom(fh):
        fh.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        mod._atomic_write(path, boom)
    assert path.read_bytes() == b"ok"
    assert _names(tmp_path) == ["f.bin"]


def test_cpu_from_is_never_an_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(gpu_dedup.HERE)
    assert (
        gpu_dedup._portable_path("results/v1.1/dedup_cpu.jsonl") == "results/v1.1/dedup_cpu.jsonl"
    )
    inside = str(gpu_dedup.HERE / "results" / "x.jsonl")
    assert gpu_dedup._portable_path(inside) == "results/x.jsonl"
    assert gpu_dedup._portable_path(str(tmp_path / "home" / "c.jsonl")) == "c.jsonl"


# --- gpu_recall.py --------------------------------------------------------------------------


GPU_VARIANTS = ("core_gpu_bf16", "core_gpu_bf16_centered", "core_gpu_fp32")
META_KEYS = {
    "variant", "precision", "train_s", "wall_s", "peak_allocated_bytes", "peak_reserved_bytes",
    "rung", "backend", "backend_detail", "engine", "emeans_rocm_version",
    "memory_estimate_bytes", "versions", "epochs", "seed", "unused_threshold", "cluster_size", "k",
    "run_id",
}  # fmt: skip


@pytest.fixture(scope="module")
def recall_cpu_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("recall")
    cache = tmp / "cache"
    out = tmp / "recall.jsonl"
    args = ["--stage", "cpu", "--bases", str(BASE), "--cache", str(cache), "--out", str(out)]
    assert gpu_recall.main(args) == 0
    return cache, out


def _copy_cache(src, dst):
    dst.mkdir()
    for p in src.iterdir():
        (dst / p.name).write_bytes(p.read_bytes())
    return dst


def test_recall_cpu_stage(recall_cpu_run):
    cache, out = recall_cpu_run
    recs = _records(out)
    assert len(recs) == 1
    r = recs[0]
    assert r["variant"] == "core_cpu"
    assert r["stage"] == "cpu"
    assert r["base_rows"] == BASE
    assert 0.0 <= r["recall"] <= 1.0
    assert r["false_drops"] == 0
    assert r["peak_gpu_bytes"] is None
    assert r["versions"]["emeans-core"]
    assert _names(cache) == [f"corpus-{BASE}.json", f"corpus-{BASE}.npz", f"exact-{BASE}.npz"]
    meta = json.loads((cache / f"corpus-{BASE}.json").read_text())
    for key in ("n", "n_pairs", "sha256", "gen_s", "exact_s", "drops", "versions"):
        assert key in meta
    assert meta["drops"] == r["exact_drops"]


def _patch_fit(monkeypatch, *, backend="gpu", precision=None, engine="emeans-rocm 0.0.0",
               rung="rocm-triton"):  # fmt: skip
    import emeans_core

    real = getattr(emeans_core.fit, "real", emeans_core.fit)

    def fake_fit(x, k, **kw):
        res = real(x, k, spherical=True, device="cpu", init="sample", nepochs=kw["nepochs"],
                   seed=kw["seed"], unused_threshold=kw["unused_threshold"])  # fmt: skip
        assert kw["device"] == "gpu" and kw["cpu_fallback"] is False
        return types.SimpleNamespace(
            labels=res.labels,
            centroids=res.centroids,
            scores=res.scores,
            backend=backend,
            precision=precision or kw["precision"],
            info={
                "train_ns": 2_000_000,
                "rung": rung,
                "backend_detail": "gpu-triton",
                "engine": engine,
                "emeans_rocm_version": "0.0.0",
                "memory_estimate_bytes": 456,
            },
        )

    fake_fit.real = real
    monkeypatch.setattr(emeans_core, "fit", fake_fit)


def test_recall_block_gpu_then_score(recall_cpu_run, tmp_path, fake_torch, monkeypatch):
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert (
        gpu_recall.main(["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]) == 0
    )
    expected = sorted(
        [f"corpus-{BASE}.json", f"corpus-{BASE}.npz", f"exact-{BASE}.npz"]
        + [f"block-{BASE}-{v}.{ext}" for v in GPU_VARIANTS for ext in ("json", "npz")]
    )
    assert _names(cache) == expected
    for v in GPU_VARIANTS:
        z = np.load(cache / f"block-{BASE}-{v}.npz")
        assert sorted(z.files) == ["centroids", "labels"]
        meta = json.loads((cache / f"block-{BASE}-{v}.json").read_text())
        assert META_KEYS <= set(meta)
        assert meta["variant"] == v
        assert meta["backend"] == "gpu"
        assert meta["versions"]["gpu"] == "Fake GPU"
    precisions = {
        json.loads((cache / f"block-{BASE}-{v}.json").read_text())["precision"]
        for v in GPU_VARIANTS
    }
    assert precisions == {"bf16", "bf16-centered", "fp32"}
    assert "empty_cache" in fake_torch.calls
    run_ids = {
        json.loads((cache / f"block-{BASE}-{v}.json").read_text())["run_id"] for v in GPU_VARIANTS
    }
    assert len(run_ids) == 1 and len(next(iter(run_ids))) == 32
    assert gpu_recall.main(["--stage", "block-gpu", "--bases", str(BASE), "--cache",
                            str(cache)]) == 0  # fmt: skip
    again = json.loads((cache / f"block-{BASE}-core_gpu_fp32.json").read_text())["run_id"]
    assert again not in run_ids

    out = tmp_path / "score.jsonl"
    args = ["--stage", "score", "--bases", str(BASE), "--cache", str(cache), "--out", str(out)]
    assert gpu_recall.main(args) == 0
    recs = _records(out)
    assert sorted(r["variant"] for r in recs) == sorted(GPU_VARIANTS)
    for r in recs:
        assert r["stage"] == "score"
        assert r["versions"]["gpu"] == "Fake GPU"
        assert r["score_versions"]["emeans-core"]
        assert "gpu" not in r["score_versions"]
        assert 0.0 <= r["recall"] <= 1.0
        assert r["false_drops"] == 0
        assert r["train_s"] == pytest.approx(2e-3)
        assert r["peak_gpu_bytes"] == 111


@pytest.mark.parametrize("kw", [{"backend": "cpu"}, {"precision": "fp16"}])
def test_recall_block_gpu_refuses_fallback(recall_cpu_run, tmp_path, fake_torch, monkeypatch,
                                           kw):  # fmt: skip
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch, **kw)
    args = ["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]
    assert gpu_recall.main(args) == 3
    assert not list(cache.glob("block-*"))


@pytest.mark.parametrize(
    "kw",
    [
        {"engine": "faiss.contrib.e_means (faiss 1.16.0)", "rung": "native-stock"},
        {"rung": "native"},
        {"engine": "emeans-rocm fork 1.0"},
    ],
)
def test_recall_block_gpu_refuses_wrong_engine(recall_cpu_run, tmp_path, fake_torch, monkeypatch,
                                               kw):  # fmt: skip
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch, **kw)
    args = ["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]
    assert gpu_recall.main(args) == 3
    assert not list(cache.glob("block-*"))


@pytest.mark.parametrize(
    "kw",
    [
        {"backend": "cpu"},
        {"engine": "faiss.contrib.e_means (faiss 1.16.0)", "rung": "native-stock"},
    ],
)
def test_recall_block_gpu_refusal_removes_older_pair(recall_cpu_run, tmp_path, fake_torch,
                                                     monkeypatch, kw):  # fmt: skip
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    args = ["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]
    _patch_fit(monkeypatch)
    assert gpu_recall.main(args) == 0
    first, *others = GPU_VARIANTS
    _patch_fit(monkeypatch, **kw)
    assert gpu_recall.main(args) == 3
    assert not (cache / f"block-{BASE}-{first}.json").exists()
    assert not (cache / f"block-{BASE}-{first}.npz").exists()
    for v in others:
        assert (cache / f"block-{BASE}-{v}.json").is_file()
        assert (cache / f"block-{BASE}-{v}.npz").is_file()


@pytest.mark.parametrize("key, value", [("engine", "faiss.contrib.e_means (faiss 1.16.0)"),
                                        ("rung", "native")])  # fmt: skip
def test_recall_score_refuses_cached_wrong_engine(recall_cpu_run, tmp_path, fake_torch,
                                                  monkeypatch, capsys, key, value):  # fmt: skip
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert (
        gpu_recall.main(["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]) == 0
    )
    js = cache / f"block-{BASE}-core_gpu_fp32.json"
    meta = json.loads(js.read_text())
    meta[key] = value
    js.write_text(json.dumps(meta))
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    args = ["--stage", "score", "--bases", str(BASE), "--cache", str(cache), "--out", str(out)]
    assert gpu_recall.main(args) == 2
    err = capsys.readouterr().err
    assert "core_gpu_fp32" in err
    assert "emeans-rocm" in err or "rocm-triton" in err
    assert not out.exists() or not _records(out)


def _score_args(cache, out):
    return ["--stage", "score", "--bases", str(BASE), "--cache", str(cache), "--out", str(out)]


def _block_gpu(cache):
    return gpu_recall.main(["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)])


def test_recall_block_gpu_crash_between_saves_leaves_no_stale_json(
    recall_cpu_run, tmp_path, fake_torch, monkeypatch
):
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert _block_gpu(cache) == 0
    first = next(iter(GPU_VARIANTS))

    def boom(path, obj):
        raise RuntimeError("crash between the saves")

    monkeypatch.setattr(gpu_recall, "_save_json", boom)
    with pytest.raises(RuntimeError):
        _block_gpu(cache)
    assert not (cache / f"block-{BASE}-{first}.json").exists()
    problems, loaded = gpu_recall.check_blockings(cache, [BASE])
    assert len(problems) == 1 and "incomplete" in problems[0] and first in problems[0]
    assert sorted(v for _b, v in loaded) == sorted(set(GPU_VARIANTS) - {first})


@pytest.mark.parametrize(
    "key, value, variant",
    [("backend", "cpu", "core_gpu_fp32"), ("precision", "fp32", "core_gpu_bf16")],
)
def test_recall_score_refuses_cached_wrong_backend_or_precision(
    recall_cpu_run, tmp_path, fake_torch, monkeypatch, capsys, key, value, variant
):
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert _block_gpu(cache) == 0
    js = cache / f"block-{BASE}-{variant}.json"
    meta = json.loads(js.read_text())
    meta[key] = value
    js.write_text(json.dumps(meta))
    capsys.readouterr()
    assert gpu_recall.main(_score_args(cache, tmp_path / "score.jsonl")) == 2
    assert variant in capsys.readouterr().err


def _edit_block(cache, variant, mutate):
    js = cache / f"block-{BASE}-{variant}.json"
    meta = json.loads(js.read_text())
    mutate(meta)
    js.write_text(json.dumps(meta))


def _blocked_cache(recall_cpu_run, tmp_path, monkeypatch):
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert _block_gpu(cache) == 0
    return cache


@pytest.mark.parametrize("key", ["emeans-rocm", "torch", "gpu", "triton"])
def test_recall_score_refuses_mixed_stacks(recall_cpu_run, tmp_path, fake_torch, monkeypatch,
                                           capsys, key):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_fp32", lambda m: m["versions"].__setitem__(key, "other"))
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 2
    err = capsys.readouterr().err
    assert "different stacks" in err
    assert f"{key}=other" in err
    assert f"base={BASE} core_gpu_fp32" in err and f"base={BASE} core_gpu_bf16" in err
    assert "--bases" in err and "block-gpu" in err
    assert not out.exists()


@pytest.mark.parametrize("key", ["backend_detail", "emeans_rocm_version"])
def test_recall_score_refuses_mixed_record_stack_fields(recall_cpu_run, tmp_path, fake_torch,
                                                        monkeypatch, capsys, key):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_fp32", lambda m: m.__setitem__(key, "other"))
    capsys.readouterr()
    assert gpu_recall.main(_score_args(cache, tmp_path / "score.jsonl")) == 2
    err = capsys.readouterr().err
    assert "different stacks" in err and f"{key}=other" in err


def test_recall_score_refuses_mixed_runs(recall_cpu_run, tmp_path, fake_torch, monkeypatch,
                                         capsys):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_fp32", lambda m: m.__setitem__("run_id", "f" * 32))
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 2
    err = capsys.readouterr().err
    assert "different block-gpu runs" in err and "f" * 32 in err
    assert f"base={BASE} core_gpu_fp32" in err and f"base={BASE} core_gpu_bf16" in err
    assert f"--bases {BASE}" in err and "fresh --out" in err
    assert not out.exists()


def test_recall_score_refuses_legacy_mixed_with_run_id(recall_cpu_run, tmp_path, fake_torch,
                                                       monkeypatch, capsys):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_fp32", lambda m: m.pop("run_id"))
    capsys.readouterr()
    assert gpu_recall.main(_score_args(cache, tmp_path / "score.jsonl")) == 2
    assert "legacy (no run id)" in capsys.readouterr().err


def test_recall_all_legacy_blockings_form_one_run(recall_cpu_run, tmp_path, fake_torch,
                                                  monkeypatch):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    for v in GPU_VARIANTS:
        _edit_block(cache, v, lambda m: m.pop("run_id"))
    problems, loaded = gpu_recall.check_blockings(cache, [BASE])
    assert problems == [] and len(loaded) == len(GPU_VARIANTS)


def test_recall_score_refuses_corrupt_block_npz(recall_cpu_run, tmp_path, fake_torch,
                                                monkeypatch, capsys):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    npz = cache / f"block-{BASE}-core_gpu_fp32.npz"
    npz.write_bytes(b"not a zip")
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 2
    err = capsys.readouterr().err
    assert f"cannot read {npz}" in err and "core_gpu_fp32" in err
    assert not out.exists()


def test_recall_foreign_corpus_is_reported_before_a_corrupt_npz(
    recall_cpu_run, tmp_path, fake_torch, monkeypatch
):
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    (cache / f"block-{BASE}-core_gpu_fp32.npz").write_bytes(b"not a zip")
    _edit_block(cache, "core_gpu_fp32", lambda m: m.__setitem__("corpus_sha256", "0" * 64))
    problems, _loaded = gpu_recall.check_blockings(cache, [BASE])
    assert len(problems) == 1 and "fitted on another corpus" in problems[0]


def test_recall_score_scores_the_constants_the_blocking_was_fitted_with(
    recall_cpu_run, tmp_path, fake_torch, monkeypatch
):
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    for v in GPU_VARIANTS:
        _edit_block(cache, v, lambda m: [m.pop(key) for key in gpu_recall.FIT_CONSTANTS])
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 0
    for r in _records(out):
        assert {key: r[key] for key in gpu_recall.FIT_CONSTANTS} == gpu_recall.LEGACY_CONSTANTS


def test_recall_score_refuses_legacy_block_when_the_script_constants_moved(
    recall_cpu_run, tmp_path, fake_torch, monkeypatch, capsys
):
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    for v in GPU_VARIANTS:
        _edit_block(cache, v, lambda m: [m.pop(key) for key in gpu_recall.FIT_CONSTANTS])
    monkeypatch.setitem(gpu_recall.FIT_CONSTANTS, "epochs", 6)
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 2
    err = capsys.readouterr().err
    assert "epochs 5" in err and "uses 6" in err and "predates" in err
    assert not out.exists()


def test_recall_score_refuses_mixed_engines(recall_cpu_run, tmp_path, fake_torch, monkeypatch,
                                            capsys):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_fp32", lambda m: m.__setitem__("engine", "emeans-rocm 9.9.9"))
    assert gpu_recall.main(_score_args(cache, tmp_path / "score.jsonl")) == 2
    assert "different stacks" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["numpy", "scikit-learn"])
def test_recall_stack_ignores_versions_outside_the_stack(recall_cpu_run, tmp_path, fake_torch,
                                                         monkeypatch, key):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_fp32", lambda m: m["versions"].__setitem__(key, "0.0.1"))
    problems, loaded = gpu_recall.check_blockings(cache, [BASE])
    assert problems == [] and len(loaded) == len(GPU_VARIANTS)


@pytest.mark.parametrize(
    "key, value",
    [("epochs", 6), ("seed", 1), ("unused_threshold", 0.2), ("cluster_size", 40), ("k", 3)],
)
def test_recall_score_refuses_other_fit_constants(recall_cpu_run, tmp_path, fake_torch,
                                                  monkeypatch, capsys, key, value):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    _edit_block(cache, "core_gpu_bf16", lambda m: m.__setitem__(key, value))
    capsys.readouterr()
    assert gpu_recall.main(_score_args(cache, tmp_path / "score.jsonl")) == 2
    err = capsys.readouterr().err
    assert "core_gpu_bf16" in err and f"{key} {value!r}" in err


def test_recall_legacy_block_without_fit_constants_passes_on_matching_k(
    recall_cpu_run, tmp_path, fake_torch, monkeypatch
):
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    for v in GPU_VARIANTS:
        _edit_block(cache, v, lambda m: [m.pop(key) for key in gpu_recall.FIT_CONSTANTS])
    problems, loaded = gpu_recall.check_blockings(cache, [BASE])
    assert problems == [] and len(loaded) == len(GPU_VARIANTS)
    monkeypatch.setitem(gpu_recall.FIT_CONSTANTS, "epochs", 6)
    problems, _loaded = gpu_recall.check_blockings(cache, [BASE])
    assert len(problems) == len(GPU_VARIANTS) and all("epochs" in p for p in problems)
    monkeypatch.setitem(gpu_recall.FIT_CONSTANTS, "epochs", gpu_recall.LEGACY_CONSTANTS["epochs"])
    _edit_block(cache, "core_gpu_bf16", lambda m: m.__setitem__("k", m["k"] + 1))
    problems, _loaded = gpu_recall.check_blockings(cache, [BASE])
    assert len(problems) == 1 and "core_gpu_bf16" in problems[0] and "k" in problems[0]


@pytest.mark.parametrize("gone", ["json", "npz"])
def test_recall_score_refuses_incomplete_blocking(recall_cpu_run, tmp_path, fake_torch,
                                                  monkeypatch, capsys, gone):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    (cache / f"block-{BASE}-core_gpu_fp32.{gone}").unlink()
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 2
    err = capsys.readouterr().err
    assert "incomplete" in err and "core_gpu_fp32" in err
    assert not out.exists()


def test_recall_score_without_any_blocking_files_is_skipped(recall_cpu_run, tmp_path, fake_torch,
                                                            monkeypatch, capsys):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    for ext in ("json", "npz"):
        (cache / f"block-{BASE}-core_gpu_fp32.{ext}").unlink()
    capsys.readouterr()
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 0
    assert "core_gpu_fp32: no complete blocking in the cache, skipped" in capsys.readouterr().out
    assert len(_records(out)) == len(GPU_VARIANTS) - 1


def test_recall_score_scores_the_blockings_it_validated(recall_cpu_run, tmp_path, fake_torch,
                                                        monkeypatch):  # fmt: skip
    cache = _blocked_cache(recall_cpu_run, tmp_path, monkeypatch)
    real = gpu_recall.check_blockings

    def check_then_wipe(*a, **k):
        result = real(*a, **k)
        for p in cache.glob("block-*"):
            p.unlink()
        for pattern in ("corpus-*", "exact-*"):
            for p in cache.glob(pattern):
                p.unlink()
        return result

    monkeypatch.setattr(gpu_recall, "check_blockings", check_then_wipe)
    out = tmp_path / "score.jsonl"
    assert gpu_recall.main(_score_args(cache, out)) == 0
    assert sorted(r["variant"] for r in _records(out)) == sorted(GPU_VARIANTS)


def test_recall_block_gpu_needs_corpus(tmp_path, fake_torch, monkeypatch):
    _patch_fit(monkeypatch)
    cache = tmp_path / "empty"
    cache.mkdir()
    args = ["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]
    assert gpu_recall.main(args) == 2
    assert fake_torch.calls == []


def test_recall_block_gpu_sha_mismatch(recall_cpu_run, tmp_path, fake_torch, monkeypatch):
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    z = dict(np.load(cache / f"corpus-{BASE}.npz"))
    z["x"][0, 0] += 1.0
    np.savez(cache / f"corpus-{BASE}.npz", **z)
    args = ["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]
    assert gpu_recall.main(args) == 2
    assert fake_torch.calls == []


def test_recall_score_refuses_blocking_of_another_corpus(recall_cpu_run, tmp_path, fake_torch,
                                                         monkeypatch, capsys):  # fmt: skip
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert (
        gpu_recall.main(["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]) == 0
    )
    js = cache / f"block-{BASE}-core_gpu_bf16.json"
    meta = json.loads(js.read_text())
    meta["corpus_sha256"] = "0" * 64
    js.write_text(json.dumps(meta))
    out = tmp_path / "score.jsonl"
    args = ["--stage", "score", "--bases", str(BASE), "--cache", str(cache), "--out", str(out)]
    assert gpu_recall.main(args) == 2
    assert "another corpus" in capsys.readouterr().err
    assert not out.exists()


def test_recall_cpu_stage_drops_stale_blockings(recall_cpu_run, tmp_path, fake_torch,
                                                monkeypatch):  # fmt: skip
    cache = _copy_cache(recall_cpu_run[0], tmp_path / "cache")
    _patch_fit(monkeypatch)
    assert (
        gpu_recall.main(["--stage", "block-gpu", "--bases", str(BASE), "--cache", str(cache)]) == 0
    )
    monkeypatch.undo()  # the CPU stage fits with the real emeans_core.fit
    out = tmp_path / "cpu.jsonl"
    args = ["--stage", "cpu", "--bases", str(BASE), "--cache", str(cache), "--out", str(out)]
    assert gpu_recall.main(args) == 0  # same corpus: the blockings stay
    assert len(list(cache.glob("block-*"))) == 2 * len(GPU_VARIANTS)
    assert gpu_recall.main([*args, "--corpus-seed", "1"]) == 0
    assert not list(cache.glob("block-*"))
