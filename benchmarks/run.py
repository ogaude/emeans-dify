"""Benchmark grid runner: one subprocess per repeat, wall-time budget, resume, JSONL records.

Quality is scored here, in the parent and outside the budget, with the shared scorer.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import engines
import gen
import machine
from scorer import spherical_inertia

HERE = Path(__file__).parent
DEFAULT_N = "50,500,10000,100000,1000000"
K_REGIMES = ("size50", "fixed100")


def k_for(regime: str, n: int) -> int:
    if regime == "size50":
        return max(1, math.ceil(n / 50))
    if regime == "fixed100":
        return 100
    raise ValueError(f"unknown k regime: {regime}")


def cell_key(dataset: str, engine: str, n: int, regime: str, k: int, d: int, seed: int) -> str:
    return f"{dataset}|{engine}|{n}|{regime}|{k}|{d}|{seed}"


def repeats_for(arg: str, n: int) -> int:
    if arg == "auto":
        return 3 if n <= 10_000 else 1
    return int(arg)


# Final statuses on resume. `error` cells (often transient) are run again. `timeout` stays done:
# with the same --budget it would time out again; raise --budget and drop the line to retry it.
DONE_STATUSES = ("ok", "skipped", "timeout")


def _done_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if path.exists():
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                # A run killed mid-write leaves a truncated last line; it is not a done cell.
                print(f"resume: ignoring unparsable line {lineno} of {path}", file=sys.stderr)
                continue
            if isinstance(rec, dict) and rec.get("status") in DONE_STATUSES and "key" in rec:
                keys.add(rec["key"])
    return keys


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A run killed mid-write leaves a last line without its newline; end it first, so the new
    # record is not glued onto it (the truncated line then stays the only unparsable one).
    if path.is_file() and path.stat().st_size:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            torn = fh.read(1) != b"\n"
    else:
        torn = False
    with path.open("a") as fh:
        fh.write(("\n" if torn else "") + json.dumps(rec) + "\n")


def _run_repeat(python: str, spec: dict, budget: float) -> dict:
    proc = subprocess.run(
        [python, str(HERE / "cell.py"), json.dumps(spec)],
        capture_output=True,
        text=True,
        timeout=budget,
        check=False,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        return {"status": "error", "error": f"exit{proc.returncode}"}
    try:
        return json.loads(lines[-1])
    except ValueError:
        # Truncated output or library noise starting with "{": record the cell, keep the grid.
        return {"status": "error", "error": "bad_output"}


class _PreRepeatFailed(Exception):
    """The --pre-repeat command exited non-zero; the run stops without recording the cell."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def _pre_repeat(cmd: str | None) -> None:
    if not cmd:
        return
    rc = subprocess.run(cmd, shell=True, check=False).returncode
    if rc != 0:
        raise _PreRepeatFailed(rc)


def run_cell(args, engine: str, n: int, regime: str, base: dict) -> dict:
    k = k_for(regime, n)
    key = cell_key(args.dataset, engine, n, regime, k, args.d, args.seed)
    rec = {
        **base,
        "key": key,
        "dataset": args.dataset,
        "engine": engine,
        "n": n,
        "d": args.d,
        "k": k,
        "k_regime": regime,
        "seed": args.seed,
        "budget_s": args.budget,
        "tag": args.tag,
        "generator": gen.params(),
    }
    if args.dataset == "realset":
        import realset

        rec["dataset_source"] = realset.dataset_source()
    if k >= n:
        return {**rec, "status": "skipped", "reason": "k >= N"}

    reps = repeats_for(args.repeats, n)
    params = {**engines.default_params(), **base["params"]}
    results: list[dict] = []
    status = "ok"
    error = None
    x = None
    for rep in range(reps):
        spec = {
            "dataset": args.dataset,
            "engine": engine,
            "n": n,
            "k": k,
            "d": args.d,
            "seed": args.seed,
            "rep": rep,
            "key": key,
            "params": params,
        }
        _pre_repeat(args.pre_repeat)
        try:
            res = _run_repeat(args.python, spec, args.budget)
        except subprocess.TimeoutExpired:
            status = "timeout"
            break
        if res["status"] != "ok":
            status = "error"
            error = res.get("error")
            break
        if x is None:
            x = gen.load_dataset(args.dataset, n, args.d, args.seed)
        cents = np.load(res["centroids_path"])
        inertia = spherical_inertia(x, cents)
        results.append(
            {
                "train_s": res["train_s"],
                "iterations": res["iterations"],
                "extras": res["extras"],
                "inertia_cos": inertia,
                "inertia_per_point": inertia / n,
            }
        )
        rec["versions"] = res["versions"]

    rec["status"] = status
    rec["params"] = params
    rec["repeats"] = results
    if error:
        rec["error"] = error
    if results and status == "ok":
        rec["n_repeats"] = len(results)
        rec["wall_s_median"] = statistics.median(r["train_s"] for r in results)
        rec["inertia_cos"] = statistics.median(r["inertia_cos"] for r in results)
        rec["inertia_per_point"] = rec["inertia_cos"] / n
        rec["iterations"] = results[0]["iterations"]
    rec.setdefault("versions", machine.versions())
    return rec


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engines", required=True)
    p.add_argument("--n", default=DEFAULT_N)
    p.add_argument("--k-regimes", default=",".join(K_REGIMES))
    p.add_argument("--d", type=int, default=768)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--budget", type=float, default=1800)
    p.add_argument("--repeats", default="auto")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--pre-cell", default=None)
    p.add_argument(
        "--pre-repeat",
        default=None,
        help="shell command run before each repeat process of a cell that trains; "
        "a non-zero exit aborts the run (exit 2) without recording the cell",
    )
    p.add_argument(
        "--stop-on-error",
        action="store_true",
        help="stop the grid (exit 3) after the first cell whose status is error or timeout",
    )
    p.add_argument("--tag", default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    done = _done_keys(out) if args.resume else set()
    base = {"machine": machine.machine_info(), "params": {}}
    for n in (int(v) for v in args.n.split(",")):
        for regime in args.k_regimes.split(","):
            for engine in args.engines.split(","):
                k = k_for(regime, n)
                key = cell_key(args.dataset, engine, n, regime, k, args.d, args.seed)
                if key in done:
                    print(f"resume: skip {key}", flush=True)
                    continue
                if args.pre_cell and k < n:
                    rc = subprocess.run(args.pre_cell, shell=True, check=False).returncode
                    if rc != 0:
                        print(f"pre-cell command failed (exit {rc}); aborting run", file=sys.stderr)
                        return 2
                t0 = time.perf_counter()
                try:
                    rec = run_cell(args, engine, n, regime, base)
                except _PreRepeatFailed as exc:
                    print(
                        f"pre-repeat command failed (exit {exc.code}); aborting run",
                        file=sys.stderr,
                    )
                    return 2
                _append(out, rec)
                print(
                    f"{key}: {rec['status']} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                if args.stop_on_error and rec["status"] in ("error", "timeout"):
                    print(f"stop-on-error: {key} {rec['status']}; stopping grid", file=sys.stderr)
                    return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
