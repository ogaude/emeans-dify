"""Sidecar exact dedup timing: `dedup_exact_gpu` against CPU `dedup_exact`.

Runs under a ROCm interpreter (torch + emeans-rocm + emeans-server installed). The data is a
seeded clustered unit-norm corpus with injected near-duplicates (cosine 0.97, about 10 % of the
rows). For each (n, d) it times both implementations (median of 3 after an untimed warm-up, one
run at n >= 200000), compares the kept list and the dropped map, and records the GPU memory peak.
One JSON line per (n, d) is appended to the output file. The GPU must be idle.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from importlib import metadata
from pathlib import Path

import numpy as np

THRESHOLD = 0.95
SIZES = (100, 500, 1000, 2000, 5000, 20000, 50000, 100000, 200000)
DIMS = (384, 768)
SEED = 7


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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    p.add_argument("--dims", default=",".join(str(d) for d in DIMS))
    args = p.parse_args(argv)

    import torch
    from emeans_server.core.dedup import dedup_exact
    from emeans_server.core.gpu import dedup_exact_gpu

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "emeans-rocm": metadata.version("emeans-rocm"),
        "numpy": metadata.version("numpy"),
    }
    warm = make_data(2000, 384)
    dedup_exact_gpu(warm, THRESHOLD)
    for d in (int(v) for v in args.dims.split(",")):
        for n in (int(v) for v in args.sizes.split(",")):
            x = make_data(n, d)
            reps = 1 if n >= 200_000 else 3
            if n < 200_000:
                dedup_exact(x[: min(n, 500)], THRESHOLD)
            cpu_s, (ck, cd) = _median_time(lambda x=x: dedup_exact(x, THRESHOLD), reps)
            torch.cuda.reset_peak_memory_stats()
            dedup_exact_gpu(x, THRESHOLD)
            torch.cuda.reset_peak_memory_stats()
            gpu_s, (gk, gd) = _median_time(lambda x=x: dedup_exact_gpu(x, THRESHOLD), reps)
            alloc = int(torch.cuda.max_memory_allocated())
            reserved = int(torch.cuda.max_memory_reserved())
            same_kept = ck == gk
            same_dropped = cd.keys() == gd.keys() and all(
                cd[j][0] == gd[j][0] for j in cd if j in gd
            )
            differing = sorted(
                (set(cd) ^ set(gd)) | {j for j in cd if j in gd and cd[j][0] != gd[j][0]}
            )
            dist = [
                min(
                    abs(float(x[j] @ x[cd[j][0]] if j in cd else x[j] @ x[gd[j][0]]) - THRESHOLD),
                    1.0,
                )
                for j in differing
            ]
            rec = {
                "n": n,
                "d": d,
                "threshold": THRESHOLD,
                "data": {"seed": SEED, "dup_fraction": 0.1, "dup_cosine": 0.97},
                "cpu_exact_s": cpu_s,
                "gpu_exact_s": gpu_s,
                "speedup": cpu_s / gpu_s if gpu_s > 0 else None,
                "repeats": reps,
                "cpu_drops": len(cd),
                "gpu_drops": len(gd),
                "identical_kept": same_kept,
                "identical_dropped": same_dropped,
                "differing_rows": len(differing),
                "max_distance_to_cut": max(dist) if dist else None,
                "min_distance_to_cut": min(dist) if dist else None,
                "gpu_peak_allocated_bytes": alloc,
                "gpu_peak_reserved_bytes": reserved,
                "versions": env,
            }
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"n={n} d={d}: cpu {cpu_s:.3f}s gpu {gpu_s:.3f}s drops {len(cd)}/{len(gd)} "
                f"same={same_kept and same_dropped} diff={len(differing)}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
