import json

import pytest

import run


def _read(path):
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def test_timeout_recorded(tmp_path):
    out = tmp_path / "o.jsonl"
    rc = run.main(
        ["--engines", "_sleep", "--n", "500", "--k-regimes", "size50", "--budget", "1",
         "--out", str(out)]
    )  # fmt: skip
    assert rc == 0
    (rec,) = _read(out)
    assert rec["status"] == "timeout"
    assert rec["budget_s"] == 1


def test_k_ge_n_skipped_without_subprocess(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("subprocess launched")

    monkeypatch.setattr(run, "_run_repeat", boom)
    out = tmp_path / "o.jsonl"
    run.main(
        ["--engines", "emeans_core_cpu", "--n", "50", "--k-regimes", "fixed100", "--out", str(out)]
    )
    (rec,) = _read(out)
    assert rec["status"] == "skipped"
    assert rec["reason"] == "k >= N"


def test_resume_skips_done(tmp_path, monkeypatch):
    out = tmp_path / "o.jsonl"
    argv = [
        "--engines",
        "emeans_core_cpu",
        "--n",
        "50",
        "--k-regimes",
        "fixed100",
        "--out",
        str(out),
    ]
    run.main(argv)
    run.main([*argv, "--resume"])
    assert len(_read(out)) == 1
    run.main(argv)
    assert len(_read(out)) == 2


def test_real_cell_record(tmp_path):
    out = tmp_path / "o.jsonl"
    run.main(
        ["--engines", "emeans_core_cpu", "--n", "500", "--k-regimes", "size50", "--budget", "300",
         "--out", str(out)]
    )  # fmt: skip
    (rec,) = _read(out)
    assert rec["status"] == "ok"
    assert rec["n_repeats"] == 3
    for field in (
        "inertia_cos",
        "inertia_per_point",
        "wall_s_median",
        "seed",
        "versions",
        "machine",
        "generator",
    ):
        assert field in rec
    assert rec["params"]["unused_threshold"] == 0.1
    assert rec["inertia_per_point"] > 0


def test_pre_cell_failure_aborts(tmp_path):
    out = tmp_path / "o.jsonl"
    rc = run.main(
        ["--engines", "emeans_core_cpu", "--n", "500", "--k-regimes", "size50", "--pre-cell", "false",
         "--out", str(out)]
    )  # fmt: skip
    assert rc == 2
    assert not out.exists()


def test_resume_retries_error_cells_and_ignores_truncated_line(tmp_path, capsys):
    out = tmp_path / "o.jsonl"
    key_err = run.cell_key("synthetic", "emeans_core_cpu", 50, "fixed100", 100, 768, 1234)
    key_ok = run.cell_key("synthetic", "lloyd_faiss", 50, "fixed100", 100, 768, 1234)
    out.write_text(
        json.dumps({"key": key_err, "status": "error", "error": "exit1"})
        + "\n"
        + json.dumps({"key": key_ok, "status": "skipped"})
        + "\n"
        + '{"key": "trunc'
    )
    assert run._done_keys(out) == {key_ok}
    assert "unparsable line 3" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ('{"status": "ok", "wall_s": 1.0}\n', {"status": "ok", "wall_s": 1.0}),
        ('{"status": "ok", "wall_s"\n', {"status": "error", "error": "bad_output"}),
        ('noise\n{"status": "ok"}\n{not json\n', {"status": "error", "error": "bad_output"}),
        ("nothing\n", {"status": "error", "error": "exit0"}),
    ],
)
def test_run_repeat_survives_garbled_child_output(monkeypatch, stdout, expected):
    import subprocess

    def fake_run(*a, **k):
        return subprocess.CompletedProcess(a, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    assert run._run_repeat("python", {}, 5.0) == expected


def test_pre_repeat_failure_aborts_before_any_repeat(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("repeat launched")

    monkeypatch.setattr(run, "_run_repeat", boom)
    out = tmp_path / "o.jsonl"
    rc = run.main(
        ["--engines", "emeans_core_cpu", "--n", "500", "--k-regimes", "size50",
         "--pre-repeat", "false", "--out", str(out)]
    )  # fmt: skip
    assert rc == 2
    assert not out.exists()


def test_pre_repeat_runs_once_per_repeat(tmp_path):
    out = tmp_path / "o.jsonl"
    log = tmp_path / "log"
    rc = run.main(
        ["--engines", "emeans_core_cpu", "--n", "500", "--k-regimes", "size50",
         "--repeats", "3", "--budget", "300", "--pre-repeat", f"echo x >> {log}",
         "--out", str(out)]
    )  # fmt: skip
    assert rc == 0
    assert len(log.read_text().splitlines()) == 3
    (rec,) = _read(out)
    assert rec["status"] == "ok"
    assert rec["versions"]["emeans-core"]
    assert "emeans-rocm" in rec["versions"]


def test_pre_repeat_not_run_for_skipped_or_resumed_cells(tmp_path, monkeypatch):
    log = tmp_path / "log"
    out = tmp_path / "o.jsonl"
    skipped = ["--engines", "emeans_core_cpu", "--n", "50", "--k-regimes", "fixed100",
               "--pre-repeat", f"echo x >> {log}", "--out", str(out)]  # fmt: skip
    assert run.main(skipped) == 0
    assert not log.exists()

    def fake_repeat(python, spec, budget):
        raise AssertionError("repeat launched")

    key = run.cell_key("synthetic", "emeans_core_cpu", 500, "size50", 10, 768, 1234)
    out.write_text(json.dumps({"key": key, "status": "ok"}) + "\n")
    monkeypatch.setattr(run, "_run_repeat", fake_repeat)
    resumed = ["--engines", "emeans_core_cpu", "--n", "500", "--k-regimes", "size50",
               "--pre-repeat", f"echo x >> {log}", "--out", str(out), "--resume"]  # fmt: skip
    assert run.main(resumed) == 0
    assert not log.exists()


def test_stop_on_error_stops_after_first_failed_cell(tmp_path):
    out = tmp_path / "o.jsonl"
    rc = run.main(
        ["--engines", "_sleep", "--n", "500,1000", "--k-regimes", "size50", "--budget", "1",
         "--stop-on-error", "--out", str(out)]
    )  # fmt: skip
    assert rc == 3
    (rec,) = _read(out)
    assert rec["status"] == "timeout"


def test_grid_continues_after_error_without_stop_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "_run_repeat", lambda *a: {"status": "error", "error": "exit1"})
    out = tmp_path / "o.jsonl"
    rc = run.main(
        ["--engines", "emeans_core_cpu", "--n", "500,1000", "--k-regimes", "size50",
         "--out", str(out)]
    )  # fmt: skip
    assert rc == 0
    recs = _read(out)
    assert [r["status"] for r in recs] == ["error", "error"]


def test_append_after_truncated_line_keeps_both_records(tmp_path, capsys):
    out = tmp_path / "o.jsonl"
    key = run.cell_key("synthetic", "lloyd_faiss", 50, "fixed100", 100, 768, 1234)
    out.write_text(json.dumps({"key": "a", "status": "ok"}) + "\n" + '{"key": "trunc')
    run._append(out, {"key": key, "status": "ok"})
    run._append(out, {"key": "c", "status": "ok"})
    lines = out.read_text().splitlines()
    assert lines[1] == '{"key": "trunc'
    assert [json.loads(line)["key"] for line in lines[2:]] == [key, "c"]
    assert run._done_keys(out) == {"a", key, "c"}
    assert "unparsable line 2" in capsys.readouterr().err
