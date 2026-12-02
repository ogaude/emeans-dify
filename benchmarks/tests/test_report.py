import json

import report


def _rec(engine, n, regime, k, status, **kw):
    base = {
        "key": f"synthetic|{engine}|{n}|{regime}|{k}|768|1234",
        "dataset": "synthetic",
        "engine": engine,
        "n": n,
        "k": k,
        "k_regime": regime,
        "d": 768,
        "seed": 1234,
        "status": status,
        "budget_s": 1800,
        "versions": {"faiss-cpu": "1.16.0"},
        "machine": {"cpu_model": "X", "cpu_count": 8, "git_sha": "abc"},
        "generator": {"generator": "mix-v1"},
        "params": {"unused_threshold": 0.1, "emeans_epochs": 5, "lloyd_iters": 25},
    }
    base.update(kw)
    return base


def _fixture(tmp_path):
    recs = [
        _rec("emeans_cpu", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.123,
             inertia_per_point=0.4321),
        _rec("lloyd_sklearn", 500, "size50", 10, "ok", iterations=25, wall_s_median=0.2,
             inertia_per_point=0.4),
        _rec("lloyd_faiss", 500, "size50", 10, "timeout"),
        _rec("emeans_cpu", 50, "fixed100", 100, "skipped", reason="k >= N"),
        _rec("lloyd_faiss", 500, "fixed100", 100, "error", error="ValueError"),
    ]  # fmt: skip
    p = tmp_path / "f.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return p


def test_table_rendering(tmp_path):
    out = tmp_path / "R.md"
    assert report.main(["--in", str(_fixture(tmp_path)), "--out", str(out)]) == 0
    text = out.read_text()
    assert "timeout > 1800 s" in text
    assert "skipped (k >= N)" in text
    assert "error (ValueError)" in text
    assert "Lloyd's (scikit-learn)" in text
    assert "Lloyd's (faiss)" in text
    assert "e-means (CPU)" in text
    assert text.count("| N | k | Engine |") == 2
    for line in text.splitlines():
        if "k-means" in line.lower():
            assert "lloyd" in line.lower()


def test_readme_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nold\n{report.END}\noutro\n")
    assert report.main(["--in", str(_fixture(tmp_path)), "--readme", str(readme)]) == 0
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n")
    assert "old" not in text and "Lloyd's (faiss)" in text


def test_readme_missing_markers_fails(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers\n")
    assert report.main(["--in", str(_fixture(tmp_path)), "--readme", str(readme)]) == 1
    assert readme.read_text() == "no markers\n"


def test_dedup_table_and_gpu_footer(tmp_path):
    rocm = _rec(
        "emeans_rocm_bf16c", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.05,
        inertia_per_point=0.4,
        repeats=[{"extras": {"gpu": "AMD Radeon RX 9060 XT", "hip": "7.16"}}],
    )  # fmt: skip
    dedup = {
        "n": 20000, "d": 384, "cpu_exact_s": 0.53, "gpu_exact_s": 0.21, "speedup": 2.52,
        "cpu_drops": 2000, "gpu_drops": 2000, "identical_kept": True,
        "identical_dropped": True, "differing_rows": 0,
        "gpu_peak_allocated_bytes": 210_000_000, "gpu_peak_reserved_bytes": 300_000_000,
    }  # fmt: skip
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps(rocm) + "\n" + json.dumps(dedup) + "\n")
    out = tmp_path / "R.md"
    assert report.main(["--in", str(p), "--out", str(out)]) == 0
    text = out.read_text()
    assert "e-means ROCm (centered BF16)" in text
    assert "GPU exact dedup against CPU exact dedup" in text
    assert "| 384 | 20000 | 0.530 | 0.210 | 2.52x | 2000 / 2000 | yes | 0.21 / 0.30 |" in text
    assert "GPU: AMD Radeon RX 9060 XT" in text


def _comp(p50, p95):
    return {"p50": p50, "p95": p95}


def test_render_latency_and_pipeline_tables(tmp_path):
    base = {
        "model": "BAAI/bge-small-en-v1.5",
        "machine": {"cpu_model": "X", "cpu_count": 8},
        "runs": 20,
        "warmup": 3,
    }
    recs = [
        {**base, "kind": "rerank", "candidates": 50, "top_n": 3, "method": "cluster",
         "embed_ms": _comp(40.0, 50.0), "diversify_ms": _comp(10.0, 12.0),
         "total_ms": _comp(51.0, 63.0)},
        {**base, "kind": "embed_only", "candidates": 50, "top_n": None, "method": None,
         "embed_ms": _comp(39.0, 48.0), "diversify_ms": _comp(0.0, 0.0),
         "total_ms": _comp(39.0, 48.0)},
        {**base, "endpoint": "cluster", "n": 100, "d": 384, "ms": _comp(5.0, 7.0)},
        {**base, "endpoint": "dedup_exact", "n": 100, "d": 384, "ms": _comp(2.0, 3.0)},
    ]  # fmt: skip
    p = tmp_path / "l.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    out = tmp_path / "R.md"
    assert report.main(["--in", str(p), "--out", str(out), "--section", "rerank"]) == 0
    text = out.read_text()
    assert "| 50 | 3 | cluster | 40.0 | 10.0 | 51.0 | 63.0 |" in text
    assert "| 50 | - | embed only | 39.0 | - | 39.0 | 48.0 |" in text
    assert "BAAI/bge-small-en-v1.5" in text
    assert "/dedup p50" not in text
    # The synthetic clustering section does not pull in the rerank table.
    assert report.main(["--in", str(p), "--out", str(out), "--section", "latency"]) == 0
    assert "embed only" not in out.read_text()
    assert report.main(["--in", str(p), "--out", str(out)]) == 0
    assert "| 100 | 2.0 | 3.0 | 5.0 | 7.0 |" in out.read_text()


def test_unknown_records_are_refused(tmp_path, capsys):
    recall = {"n": 21500, "variant": "cpu_numpy", "recall": 0.92, "peak_gpu_bytes": None}
    dify = {"kind": "dify_hit_test", "wall_ms": _comp(90.0, 110.0)}
    p = tmp_path / "u.jsonl"
    p.write_text(json.dumps(recall) + "\n" + json.dumps(dify) + "\n")
    out = tmp_path / "R.md"
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\nold\n{report.END}\n")
    assert report.main(["--in", str(p), "--out", str(out), "--readme", str(readme)]) == 2
    assert "unknown kind" in capsys.readouterr().err
    assert not out.exists()
    assert "old" in readme.read_text()


def test_no_heading_without_a_table():
    rec = _rec("emeans_cpu", 500, "other_regime", 10, "ok", iterations=5, wall_s_median=0.1,
               inertia_per_point=0.4)  # fmt: skip
    assert "### Latency on synthetic data" not in report.render_sections([rec])


def test_footer_keeps_every_version():
    a = _rec("emeans_cpu", 500, "size50", 10, "skipped")
    b = _rec("emeans_cpu", 50, "size50", 1, "skipped", versions={"faiss-cpu": "1.15.0"})
    assert "faiss-cpu 1.16.0 / 1.15.0" in report._footer([a, b])


def test_dedup_null_speedup_renders_dash():
    dedup = {
        "n": 50, "d": 384, "cpu_exact_s": 0.001, "gpu_exact_s": 0.0, "speedup": None,
        "cpu_drops": 0, "gpu_drops": 0, "identical_kept": True, "identical_dropped": True,
        "differing_rows": 0, "gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None,
    }  # fmt: skip
    assert "| 384 | 50 | 0.001 | 0.000 | - | 0 / 0 | yes | - / - |" in "\n".join(
        report.render_dedup([dedup])
    )


def test_resumed_cell_shows_latest_record_only():
    err = _rec("emeans_cpu", 500, "size50", 10, "error", error="exit1")
    ok = _rec("emeans_cpu", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.1,
              inertia_per_point=0.4)  # fmt: skip
    text = report.render_sections([err, ok])
    assert "error (exit1)" not in text
    assert text.count("| 500 | 10 | e-means (CPU) |") == 1
