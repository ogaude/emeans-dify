"""Sidecar exact dedup timing on emeans-core: GPU `dedup_exact_gpu_report` against CPU `dedup_exact`.

The work is split in two processes so the GPU process holds the GPU only for GPU work:

- `--side cpu` (a CPU-only interpreter, e.g. emeans-server/.venv; no GPU go needed): for each
  (n, d) it builds the data, saves it to `<cache>/data-<n>-<d>.npy` (its sha256 goes into the
  record), times the sidecar's CPU `dedup_exact`, saves the decisions to
  `<cache>/decisions-<n>-<d>.npz` (`kept`, `dropped`, `rep`, `sim`; sha256 in the record) and, from `--hybrid-min-n`
  rows on, times the sidecar's `cluster` plus `dedup_hybrid` (recall against exact). One
  `kind: "dedup_cpu"` record per (n, d).
- `--side gpu --cpu-ref FILE` (a ROCm interpreter; the GPU must be idle, run
  scripts/gpu_idle_check.sh first): checks every requested (n, d) has a CPU record, and a data
  file and a decision file whose sha256 match that record, before torch is imported, then times
  `dedup_exact_gpu_report` on the cached data and compares it with the cached CPU decisions.
  If a duplicate check reports that it ran on the CPU (emeans-core redoes a failed GPU check on
  the CPU), it stops with exit 3 and writes no record for that cell.

Both sides run the sidecar's own functions, which run on emeans-core (its GPU path drives
emeans-rocm on AMD). The data is a seeded clustered unit-norm corpus with injected
near-duplicates (cosine 0.97, about 10 % of the rows). Timings are the median of 3 after an
untimed warm-up, one run at n >= 200000 (hybrid: one run at n >= 100000). Every cache file is
written to a temporary name and renamed, so a present file is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import machine

THRESHOLD = 0.95
SIZES = (100, 500, 1000, 2000, 5000, 20000, 50000, 100000, 200000)
DIMS = (384, 768)
SEED = 7
NEIGHBOURS = 16
CLUSTER_SIZE = 50
HYBRID_MIN_N = 5000
HERE = Path(__file__).resolve().parent


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def make_data(n: int, d: int, seed: int = SEED) -> np.ndarray:
    """Clustered unit rows plus ~10 % near-duplicates at cosine 0.97, shuffled."""
    rng = np.random.default_rng(seed)
    n_dup = n // 10
    n_base = n - n_dup
    k_true = int(min(200, max(4, n_base // 250)))
    centers = _unit(rng.normal(size=(k_true, d)))
    lab = rng.integers(0, k_true, size=n_base)
    x = _unit(centers[lab] + 1.2 * rng.normal(size=(n_base, d)).astype(np.float32) / np.sqrt(d))
    src = rng.choice(n_base, size=n_dup, replace=False)
    eps = np.sqrt((1.0 / 0.97**2 - 1.0) / d)
    dup = _unit(x[src] + eps * rng.normal(size=(n_dup, d)).astype(np.float32))
    x = np.concatenate([x, dup])
    return np.ascontiguousarray(x[rng.permutation(n)], dtype=np.float32)


def _median_time(fn, reps: int) -> tuple[float, object]:
    times, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, write) -> None:
    """Write through a temporary name in the same directory, flush it to disk, then rename; the
    temporary file is removed if the write fails."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def data_path(cache: Path, n: int, d: int) -> Path:
    return cache / f"data-{n}-{d}.npy"


def decisions_path(cache: Path, n: int, d: int) -> Path:
    return cache / f"decisions-{n}-{d}.npz"


def _save_decisions(path: Path, kept, dropped: dict) -> None:
    order = sorted(dropped)
    arrays = {
        "kept": np.asarray(kept, dtype=np.int64),
        "dropped": np.asarray(order, dtype=np.int64),
        "rep": np.asarray([dropped[j][0] for j in order], dtype=np.int64),
        "sim": np.asarray([dropped[j][1] for j in order], dtype=np.float64),
    }
    _atomic_write(path, lambda fh: np.savez(fh, **arrays))


def _load_decisions(path: Path) -> tuple[list[int], dict[int, tuple[int, float]]]:
    z = np.load(path)
    dropped = {
        int(j): (int(r), float(s)) for j, r, s in zip(z["dropped"], z["rep"], z["sim"], strict=True)
    }
    return [int(i) for i in z["kept"]], dropped


def _false_drops(x: np.ndarray, dropped: dict) -> int:
    x64 = x.astype(np.float64)
    return sum(1 for j, (r, _s) in dropped.items() if float(x64[j] @ x64[r]) < THRESHOLD - 1e-6)


def _grid(args) -> list[tuple[int, int]]:
    return [
        (n, d)
        for d in (int(v) for v in args.dims.split(","))
        for n in (int(v) for v in args.sizes.split(","))
    ]


def _portable_path(path: str) -> str:
    """`path` relative to benchmarks/ when it is inside it, else its file name only: a committed
    record must not carry a local absolute path."""
    p = Path(path).resolve()
    try:
        return p.relative_to(HERE).as_posix()
    except ValueError:
        return p.name


def _append(out: Path, rec: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    # A run killed mid-write leaves a last line without its newline; end it first, so the new
    # record is not glued onto it (the truncated line then stays the only unparsable one).
    if out.is_file() and out.stat().st_size:
        with out.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            torn = fh.read(1) != b"\n"
    else:
        torn = False
    with out.open("a") as fh:
        fh.write(("\n" if torn else "") + json.dumps(rec) + "\n")


def run_cpu(args) -> int:
    from emeans_server.core.cluster import cluster
    from emeans_server.core.dedup import dedup_exact, dedup_hybrid

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    info, vers = machine.machine_info(), machine.versions()
    for n, d in _grid(args):
        x = make_data(n, d)
        dpath = data_path(cache, n, d)
        _atomic_write(dpath, lambda fh, x=x: np.save(fh, x))
        reps = 1 if n >= 200_000 else 3
        if n < 200_000:
            dedup_exact(x[: min(n, 500)], THRESHOLD)
        cpu_s, (kept, dropped) = _median_time(lambda x=x: dedup_exact(x, THRESHOLD), reps)
        cpath = decisions_path(cache, n, d)
        _save_decisions(cpath, kept, dropped)
        hybrid = None
        if n >= args.hybrid_min_n:
            k = -(-n // CLUSTER_SIZE)
            h_reps = 1 if n >= 100_000 else 3

            def _hybrid(x=x, k=k):
                t0 = time.perf_counter()
                res = cluster(x, k)
                t1 = time.perf_counter()
                hd = dedup_hybrid(x, THRESHOLD, res.labels, res.centroids, NEIGHBOURS)[1]
                return t1 - t0, time.perf_counter() - t1, hd

            hyb_s, (cl_s, dd_s, hd) = _median_time(_hybrid, h_reps)
            hybrid = {
                "s": hyb_s,
                "cluster_s": cl_s,
                "dedup_s": dd_s,
                "repeats": h_reps,
                "k": k,
                "neighbours": NEIGHBOURS,
                "cluster_size": CLUSTER_SIZE,
                "drops": len(hd),
                "recall": len(set(hd) & set(dropped)) / max(1, len(dropped)),
                "false_drops": _false_drops(x, hd),
            }
        rec = {
            "kind": "dedup_cpu",
            "n": n,
            "d": d,
            "threshold": THRESHOLD,
            "data": {"seed": SEED, "dup_fraction": 0.1, "dup_cosine": 0.97},
            "data_sha256": sha256_file(dpath),
            "decisions_sha256": sha256_file(cpath),
            "cpu_exact_s": cpu_s,
            "repeats": reps,
            "cpu_drops": len(dropped),
            "hybrid": hybrid,
            "machine": info,
            "versions": vers,
        }
        _append(out, rec)
        hyb = f" hybrid {hybrid['s']:.3f}s recall {hybrid['recall']:.4f}" if hybrid else ""
        print(f"n={n} d={d}: cpu exact {cpu_s:.3f}s drops {len(dropped)}{hyb}", flush=True)
    return 0


def _cpu_refs(path: Path) -> dict[tuple[int, int], dict]:
    refs: dict[tuple[int, int], dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "dedup_cpu":
                refs[(r["n"], r["d"])] = r  # the last record of a cell wins
    return refs


def check_gpu_inputs(args) -> tuple[dict, list[str]]:
    """CPU records and cache files for every requested cell; the problems found, if any."""
    cache, ref = Path(args.cache), Path(args.cpu_ref)
    if not ref.is_file():
        return {}, [f"CPU records {ref} not found"]
    refs = _cpu_refs(ref)
    problems = []
    for n, d in _grid(args):
        r = refs.get((n, d))
        if r is None:
            problems.append(f"n={n} d={d}: no dedup_cpu record in {ref}")
            continue
        dpath, cpath = data_path(cache, n, d), decisions_path(cache, n, d)
        if not dpath.is_file():
            problems.append(f"n={n} d={d}: {dpath} missing")
        elif sha256_file(dpath) != r.get("data_sha256"):
            problems.append(f"n={n} d={d}: {dpath} sha256 differs from the CPU record")
        if not cpath.is_file():
            problems.append(f"n={n} d={d}: {cpath} missing")
        elif sha256_file(cpath) != r.get("decisions_sha256"):
            # Also refuses a CPU record written before decisions_sha256 existed.
            problems.append(f"n={n} d={d}: {cpath} sha256 differs from the CPU record")
        elif len(_load_decisions(cpath)[1]) != r.get("cpu_drops"):
            problems.append(f"n={n} d={d}: {cpath} drop count differs from the CPU record")
    return refs, problems


def _refuse_cpu_check(n: int, d: int, devices: set[str]) -> int:
    print(
        f"error: n={n} d={d}: duplicate check ran on {sorted(devices)}, not the GPU; "
        "stopping, nothing written for this cell",
        file=sys.stderr,
    )
    return 3


def run_gpu(args) -> int:
    refs, problems = check_gpu_inputs(args)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        print("error: run --side cpu first; the GPU was not touched", file=sys.stderr)
        return 2

    import torch
    from emeans_server.core.gpu import dedup_exact_gpu_report

    cache, out = Path(args.cache), Path(args.out)
    vers = {
        **machine.versions(),
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
    }
    info = machine.machine_info()
    warm = dedup_exact_gpu_report(make_data(2000, 384), THRESHOLD)[2]
    if warm.get("check_device") != "gpu":
        print(
            f"error: warm-up duplicate check ran on {warm.get('check_device')}, not the GPU; "
            "stopping, nothing written",
            file=sys.stderr,
        )
        return 3
    for n, d in _grid(args):
        ref = refs[(n, d)]
        x = np.load(data_path(cache, n, d))
        ck, cd = _load_decisions(decisions_path(cache, n, d))
        reps = 1 if n >= 200_000 else 3
        devices: set[str] = set()

        def _gpu(x=x, devices=devices):
            kept, dropped, inf = dedup_exact_gpu_report(x, THRESHOLD)
            devices.add(str(inf.get("check_device")))
            return kept, dropped

        torch.cuda.reset_peak_memory_stats()
        _gpu()
        if devices != {"gpu"}:
            return _refuse_cpu_check(n, d, devices)
        torch.cuda.reset_peak_memory_stats()
        gpu_s, (gk, gd) = _median_time(_gpu, reps)
        if devices != {"gpu"}:
            # emeans-core redoes a GPU duplicate check that fails once started on the CPU, even
            # with cpu_fallback=False; that time must not be recorded as a GPU time.
            return _refuse_cpu_check(n, d, devices)
        alloc = int(torch.cuda.max_memory_allocated())
        reserved = int(torch.cuda.max_memory_reserved())
        same_kept = ck == gk
        same_dropped = cd.keys() == gd.keys() and all(cd[j][0] == gd[j][0] for j in cd if j in gd)
        differing = sorted(
            (set(cd) ^ set(gd)) | {j for j in cd if j in gd and cd[j][0] != gd[j][0]}
        )
        x64 = x.astype(np.float64)
        dist = [
            min(abs(float(x64[j] @ x64[cd[j][0] if j in cd else gd[j][0]]) - THRESHOLD), 1.0)
            for j in differing
        ]
        cpu_s = ref["cpu_exact_s"]
        rec = {
            "n": n,
            "d": d,
            "threshold": THRESHOLD,
            "data": {"seed": SEED, "dup_fraction": 0.1, "dup_cosine": 0.97},
            "cpu_exact_s": cpu_s,
            "gpu_exact_s": gpu_s,
            "speedup": cpu_s / gpu_s if gpu_s > 0 else None,
            "repeats": reps,
            "cpu_drops": ref["cpu_drops"],
            "gpu_drops": len(gd),
            "identical_kept": same_kept,
            "identical_dropped": same_dropped,
            "differing_rows": len(differing),
            "max_distance_to_cut": max(dist) if dist else None,
            "min_distance_to_cut": min(dist) if dist else None,
            "gpu_peak_allocated_bytes": alloc,
            "gpu_peak_reserved_bytes": reserved,
            "check_devices": sorted(devices),
            "cpu_from": _portable_path(args.cpu_ref),
            "data_sha256": ref["data_sha256"],
            "decisions_sha256": ref["decisions_sha256"],
            "machine": info,
            "versions": vers,
        }
        _append(out, rec)
        print(
            f"n={n} d={d}: cpu {cpu_s:.3f}s gpu {gpu_s:.3f}s drops {len(cd)}/{len(gd)} "
            f"same={same_kept and same_dropped} diff={len(differing)} check={sorted(devices)}",
            flush=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--side", choices=["cpu", "gpu"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    p.add_argument("--dims", default=",".join(str(d) for d in DIMS))
    p.add_argument("--cache", default=".cache/gpu_dedup")
    p.add_argument("--hybrid-min-n", type=int, default=HYBRID_MIN_N)
    p.add_argument("--cpu-ref", default=None, help="dedup_cpu records (required with --side gpu)")
    args = p.parse_args(argv)
    if args.side == "cpu":
        return run_cpu(args)
    if not args.cpu_ref:
        p.error("--side gpu needs --cpu-ref")
    return run_gpu(args)


if __name__ == "__main__":
    raise SystemExit(main())
