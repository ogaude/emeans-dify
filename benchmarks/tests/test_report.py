import json

import pytest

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
    dify = {"kind": "dify_hit_test", "wall_ms": _comp(90.0, 110.0)}
    p = tmp_path / "u.jsonl"
    p.write_text(json.dumps(dify) + "\n")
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


def test_dedup_cpu_check_is_not_shown_as_gpu_time():
    rec = {**_gpu_dedup({"emeans-core": "0.2.5"}), "check_devices": ["cpu", "gpu"]}
    text = "\n".join(report.render_dedup([rec]))
    assert "| 0.210 (check ran on cpu/gpu) | - |" in text
    ok = {**_gpu_dedup({"emeans-core": "0.2.5"}), "check_devices": ["gpu"]}
    assert "| 0.210 | 2.52x |" in "\n".join(report.render_dedup([ok]))


def test_resumed_cell_shows_latest_record_only():
    err = _rec("emeans_cpu", 500, "size50", 10, "error", error="exit1")
    ok = _rec("emeans_cpu", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.1,
              inertia_per_point=0.4)  # fmt: skip
    text = report.render_sections([err, ok])
    assert "error (exit1)" not in text
    assert text.count("| 500 | 10 | e-means (CPU) |") == 1


def test_labels_and_order():
    assert report.LABELS["emeans_core_cpu"] == "e-means (emeans-core, CPU)"
    assert report.LABELS["emeans_core_gpu_bf16c"] == "e-means (emeans-core, GPU, centered BF16)"
    assert report.LABELS["emeans_core_gpu_fp32"] == "e-means (emeans-core, GPU, FP32)"
    assert report.LABELS["emeans_cpu"] == "e-means (CPU)"
    assert report.LABELS["emeans_rocm_bf16c"] == "e-means ROCm (centered BF16)"
    assert report.ENGINE_ORDER == [
        "emeans_core_cpu",
        "lloyd_sklearn",
        "lloyd_faiss",
        "emeans_core_gpu_bf16c",
        "emeans_core_gpu_fp32",
        "emeans_cpu",
        "emeans_rocm_bf16c",
        "emeans_rocm_fp32",
    ]


def _recall(variant, recall=0.9213, **kw):
    rec = {
        "n": 21500, "base_rows": 20000, "variant": variant, "k": 430, "recall": recall,
        "agree": 1.0, "false_drops": 0, "train_s": 0.35, "hybrid_dedup_s": 3.47,
        "exact_cpu_s": 0.62, "peak_gpu_bytes": None,
    }  # fmt: skip
    rec.update(kw)
    return rec


def _dedup_cpu(n, hybrid=None):
    return {
        "kind": "dedup_cpu", "n": n, "d": 384, "cpu_exact_s": 0.25, "cpu_drops": 500,
        "data_sha256": "0" * 64, "hybrid": hybrid,
        "versions": {"emeans-core": "0.2.5", "emeans-rocm": None, "numpy": "2.5.5"},
        "machine": {"cpu_model": "X", "cpu_count": 8, "git_sha": "abc"},
    }  # fmt: skip


def _gpu_dedup(versions):
    return {
        "n": 20000, "d": 384, "cpu_exact_s": 0.53, "gpu_exact_s": 0.21, "speedup": 2.52,
        "cpu_drops": 2000, "gpu_drops": 2000, "identical_kept": True,
        "identical_dropped": True, "differing_rows": 0,
        "gpu_peak_allocated_bytes": 210_000_000, "gpu_peak_reserved_bytes": 300_000_000,
        "versions": versions,
    }  # fmt: skip


def test_recall_table():
    v11 = _recall("core_gpu_bf16_centered", peak_gpu_bytes=1_500_000_000)
    v10 = _recall("gpu_bf16_centered", recall=0.8)
    text = report.render_sections([v11])
    assert (
        "| 21500 | 430 | e-means (emeans-core, GPU, centered BF16) | 0.921 | 1.000 | 0 | " in text
    )
    assert "| 1.50 |" in text
    assert "| 21500 | 430 | e-means ROCm (centered BF16) | 0.800 |" in report.render_sections([v10])
    labels = set(report.RECALL_LABELS.values())
    assert len(labels) == len(report.RECALL_LABELS)


def _stack(rocm):
    return {"emeans-core": "0.2.5", "emeans-rocm": rocm, "torch": "2.14", "gpu": "G", "hip": "7"}


def test_recall_refuses_mixed_gpu_stacks(tmp_path, capsys):
    a = _recall("core_gpu_bf16", versions=_stack("0.2.16"))
    b = _recall("core_gpu_fp32", versions=_stack("0.2.17"))
    path = _write(tmp_path / "a.jsonl", [a, b])
    out = tmp_path / "out.md"
    assert report.main(["--in", str(path), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "mix stacks" in err and "emeans-rocm=0.2.16" in err and "emeans-rocm=0.2.17" in err
    assert "n=21500 core_gpu_bf16" in err and "n=21500 core_gpu_fp32" in err
    assert not out.exists()


def _mixed_gpu_file(tmp_path):
    a = _recall("core_gpu_bf16", versions=_stack("0.2.16"))
    b = _recall("core_gpu_fp32", versions=_stack("0.2.17"))
    return _write(tmp_path / "a.jsonl", [a, b, _rec("emeans_core_cpu", 500, "size50", 10, "ok",
                  iterations=5, wall_s_median=0.1, inertia_per_point=0.4)])  # fmt: skip


def test_mixed_recall_stacks_do_not_block_other_sections(tmp_path):
    path = _mixed_gpu_file(tmp_path)
    out = tmp_path / "out.md"
    assert report.main(["--in", str(path), "--section", "latency", "--out", str(out)]) == 0
    assert out.is_file()
    readme = tmp_path / "README.md"
    readme.write_text(f"a\n{report.START}\nold\n{report.END}\nb\n")
    args = ["--in", str(path), "--section", "latency", "--readme", str(readme)]
    assert report.main(args) == 0
    assert "old" not in readme.read_text()
    assert report.main(["--in", str(path), "--section", "recall", "--out", str(out)]) == 2


def test_recall_refuses_mixed_cpu_baseline(tmp_path, capsys):
    a = _recall("core_cpu", versions={"emeans-core": "0.2.5", "faiss-cpu": "1.16.0"})
    b = _recall("core_cpu", n=43000, versions={"emeans-core": "0.2.5", "faiss-cpu": "1.17.0"})
    path = _write(tmp_path / "a.jsonl", [a, b])
    assert report.main(["--in", str(path), "--out", str(tmp_path / "o.md")]) == 2
    err = capsys.readouterr().err
    assert "CPU baseline" in err and "mix stacks" in err
    assert "faiss-cpu=1.16.0" in err and "faiss-cpu=1.17.0" in err
    assert "n=21500 core_cpu" in err and "n=43000 core_cpu" in err and "--stage cpu" in err


def test_recall_refuses_cpu_baseline_from_another_emeans_core(tmp_path, capsys):
    cpu = _recall("core_cpu", versions={"emeans-core": "0.2.4", "faiss-cpu": "1.16.0"})
    gpu = _recall("core_gpu_bf16", versions=_stack("0.2.16"))
    path = _write(tmp_path / "a.jsonl", [cpu, gpu])
    assert report.main(["--in", str(path), "--out", str(tmp_path / "o.md")]) == 2
    err = capsys.readouterr().err
    assert "emeans-core=0.2.4" in err and "emeans-core=0.2.5" in err


def test_mixed_stacks_is_a_value_error_raised_by_render_sections():
    a = _recall("core_gpu_bf16", versions=_stack("0.2.16"))
    b = _recall("core_gpu_fp32", versions=_stack("0.2.17"))
    with pytest.raises(report.MixedStacks):
        report.render_sections([a, b])
    assert issubclass(report.MixedStacks, ValueError)


def test_recall_cpu_rows_do_not_trigger_the_stack_check():
    cpu = _recall("core_cpu", versions={"emeans-core": "0.2.5", "emeans-rocm": None})
    gpu = _recall("core_gpu_bf16", versions=_stack("0.2.16"))
    gpu2 = _recall("core_gpu_fp32", n=43000, versions=_stack("0.2.16"))
    assert report.recall_stack_problem([cpu, gpu, gpu2]) is None
    assert "e-means (emeans-core, CPU)" in report.render_sections([cpu, gpu, gpu2])


def test_dedup_cpu_table():
    hyb = {"s": 0.5, "k": 400, "neighbours": 16, "cluster_size": 50, "drops": 499,
           "recall": 0.998, "false_drops": 0}  # fmt: skip
    text = report.render_sections([_dedup_cpu(100), _dedup_cpu(20000, hyb)])
    assert "| 384 | 100 | 0.250 | 500 | - | - | - |" in text
    assert "| 384 | 20000 | 0.250 | 500 | 0.500 | 0.998 | 0 |" in text


def test_gpu_dedup_note_by_versions():
    core = "\n".join(report.render_dedup([_gpu_dedup({"emeans-core": "0.2.5"})]))
    old = "\n".join(report.render_dedup([_gpu_dedup({"emeans-rocm": "0.2.11"})]))
    assert "emeans-core" in core
    assert "emeans-core" not in old
    assert "`dedup_exact_gpu` and `dedup_exact` are the sidecar's own functions" in old


def _write(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return path


def test_v11_and_v10_sections(tmp_path):
    a = _write(tmp_path / "a.jsonl", [
        _rec("emeans_core_cpu", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.1,
             inertia_per_point=0.4,
             versions={"emeans-core": "0.2.5", "emeans-rocm": None, "faiss-cpu": "1.16.0"}),
        _dedup_cpu(100),
    ])  # fmt: skip
    b = _write(tmp_path / "b.jsonl", [
        _rec("emeans_cpu", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.2,
             inertia_per_point=0.4, versions={"faiss-cpu": "1.16.0"}),
        _recall("cpu_numpy", versions={"emeans-rocm": "0.2.11", "gpu": "G", "hip": "7"}),
    ])  # fmt: skip
    x = tmp_path / "x.md"
    x.write_text("EXTRA-V11 paragraph\n")
    y = tmp_path / "y.md"
    y.write_text("EXTRA-V10 paragraph\n")
    out = tmp_path / "R.md"
    args = ["--in", str(a), "--extra", str(x), "--v10-in", str(b), "--v10-extra", str(y)]
    assert report.main([*args, "--out", str(out)]) == 0
    text = out.read_text()
    i11 = text.index("## v1.1 results (emeans-core)")
    i10 = text.index("## v1.0 results (history)")
    assert i11 < i10
    v11, v10 = text[i11:i10], text[i10:]
    assert "e-means (emeans-core, CPU)" in v11 and "e-means (CPU)" not in v11
    assert "e-means (CPU)" in v10 and "emeans-core, CPU" not in v10
    assert "EXTRA-V11 paragraph" in v11 and v11.index("EXTRA-V11") > v11.index("| 384 | 100 |")
    assert "EXTRA-V10 paragraph" in v10 and v10.index("EXTRA-V10") > v10.index("| 21500 |")
    first = v10.split("\n\n")[1]
    assert "v1.0 code" in first and "NumpyEmeans" in first and "emeans-rocm 0.2.11" in first
    assert "no longer" in first
    assert v11.count("### Run details") == 1 and v10.count("### Run details") == 1
    assert "None" not in text
    assert "emeans-core 0.2.5" in v11
    assert "emeans-rocm 0.2.11" in v10
    for line in text.splitlines():
        if "k-means" in line.lower():
            assert "lloyd" in line.lower()


def test_readme_gets_v11_only(tmp_path):
    a = _write(tmp_path / "a.jsonl", [_dedup_cpu(100)])
    b = _write(tmp_path / "b.jsonl", [_recall("cpu_numpy")])
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\nold\n{report.END}\n")
    assert report.main(["--in", str(a), "--v10-in", str(b), "--readme", str(readme)]) == 0
    text = readme.read_text()
    assert "| 384 | 100 |" in text
    assert "21500" not in text and "v1.0" not in text


def test_v10_dify_record_refused(tmp_path):
    a = _write(tmp_path / "a.jsonl", [_dedup_cpu(100)])
    b = _write(tmp_path / "b.jsonl", [{"kind": "dify_hit_test", "wall_ms": _comp(1.0, 2.0)}])
    out = tmp_path / "R.md"
    assert report.main(["--in", str(a), "--v10-in", str(b), "--out", str(out)]) == 2
    assert not out.exists()


def test_unparsable_line_is_named(tmp_path, capsys):
    good = json.dumps(_rec("emeans_cpu", 500, "size50", 10, "skipped"))
    path = tmp_path / "t.jsonl"
    path.write_text(good + "\n" + '{"key": "trunc' + "\n" + good + "\n")
    assert report.main(["--in", str(path), "--out", str(tmp_path / "R.md")]) == 2
    assert f"{path}:2: not a JSON record" in capsys.readouterr().err
    assert not (tmp_path / "R.md").exists()


def test_rerun_dedup_and_recall_rows_show_latest_record_only():
    old_gpu = {**_gpu_dedup({"emeans-core": "0.2.5"}), "gpu_exact_s": 9.0}
    new_gpu = _gpu_dedup({"emeans-core": "0.2.5"})
    old_cpu = {**_dedup_cpu(100), "cpu_exact_s": 9.0}
    new_cpu = _dedup_cpu(100)
    old_rec = _recall("core_gpu_fp32", recall=0.5)
    new_rec = _recall("core_gpu_fp32")
    other = _recall("core_cpu")
    text = report.render_sections([old_gpu, old_cpu, old_rec, other, new_gpu, new_cpu, new_rec])
    assert text.count("| 384 | 20000 | 0.530 |") == 1
    assert "| 0.210 |" in text and "9.000" not in text
    assert text.count("| 384 | 100 | 0.250 | 500 |") == 1
    assert text.count("e-means (emeans-core, GPU, FP32) |") == 1
    assert "| 0.921 |" in text and "| 0.500 |" not in text
    assert "e-means (emeans-core, CPU) | 0.921 |" in text


def test_footer_lists_every_seed_budget_and_generator():
    a = _rec("emeans_cpu", 500, "size50", 10, "skipped")
    b = _rec("emeans_cpu", 50, "size50", 1, "skipped", seed=99, budget_s=600.0, params={},
             generator={"generator": "mix-v2"})  # fmt: skip
    c = _rec("lloyd_faiss", 50, "size50", 1, "skipped", budget_s=1800.0, dataset="realset",
             generator={"generator": "ignored"})  # fmt: skip
    foot = report._footer([a, b, c])
    assert "- Seed: 1234 / 99; dimension d = 768" in foot
    assert '- Generator: {"generator": "mix-v1"} / {"generator": "mix-v2"}' in foot
    assert "ignored" not in foot
    assert "- Wall budget per cell: 1800 / 600 s" in foot
    assert "- unused_threshold: 0.1" in foot
    assert "- e-means epochs: 5; Lloyd's iterations: 25" in foot


def test_short_engine():
    assert report._short_engine("emeans-rocm 0.2.16") == "emeans-rocm 0.2.16"
    assert report._short_engine("faiss-cpu 1.16.0 NumpyEmeans") == "faiss-cpu 1.16.0"
    assert report._short_engine("faiss.contrib.e_means (faiss 1.16.0)") == "faiss e_means 1.16.0"
    assert report._short_engine("something else") == "something else"


def _reps(*engines):
    return [{"extras": {"engine": e} if e else {}} for e in engines]


def test_engine_source_values():
    assert report._engine_source({}) == "-"
    assert report._engine_source({"repeats": []}) == "-"
    assert report._engine_source({"repeats": [{"extras": None}, "x", {"extras": {}}]}) == "-"
    one = {"repeats": _reps("emeans-rocm 0.2.16", "emeans-rocm 0.2.16")}
    assert report._engine_source(one) == "emeans-rocm 0.2.16"
    mixed = {"repeats": _reps("emeans-rocm 0.2.16", "faiss-cpu 1.16.0 NumpyEmeans", None)}
    assert report._engine_source(mixed) == "emeans-rocm 0.2.16 / faiss-cpu 1.16.0"


def test_engine_source_column_rendering():
    ok = _rec("emeans_core_gpu_fp32", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.1,
              inertia_per_point=0.4, repeats=_reps("emeans-rocm 0.2.16"))  # fmt: skip
    assert "| emeans-rocm 0.2.16 |" in report._row(ok)
    lloyd = _rec("lloyd_sklearn", 500, "size50", 10, "ok", iterations=5, wall_s_median=0.1,
                 inertia_per_point=0.4)  # fmt: skip
    assert "| - | 5 |" in report._row(lloyd)
    for status in ("skipped", "timeout", "error"):
        row = report._row(_rec("emeans_cpu", 500, "size50", 10, status, error="E"))
        assert "| - | - | - | - |" in row
    head = report._table([ok])[:2]
    assert head[0] == (
        "| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point "
        "| Status |"
    )
    assert head[1] == "|---:|---:|---|---|---:|---:|---:|---|"
