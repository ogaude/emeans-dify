"""Hybrid-blocking recall on the low-contrast corpus, on emeans-core: CPU against GPU blocking.

The corpus is the `make_low_contrast` generator of emeans-server/tests/test_dedup_recall.py,
loaded by file path. Blocking is e-means through emeans-core (the sidecar's CPU `cluster`, or
`emeans_core.fit` on the GPU, which drives emeans-rocm on AMD); dedup is the sidecar's CPU
`dedup_hybrid` (16 neighbours, threshold 0.95), scored against its CPU `dedup_exact`:

    recall = |hybrid dropped & exact dropped| / |exact dropped|
    agree  = share of the blocking labels equal to an FP32 argmax over its own centroids

Three stages, so the GPU process holds the GPU only for the GPU fits:

- `--stage cpu` (a CPU-only interpreter, e.g. emeans-server/.venv): per base generates and caches
  the corpus, times exact dedup, then runs the `core_cpu` variant end to end; one record each.
- `--stage block-gpu` (a ROCm interpreter; the GPU must be idle, run scripts/gpu_idle_check.sh
  first): checks the corpus caches before torch is imported, then fits each GPU variant
  (`core_gpu_bf16`, `core_gpu_bf16_centered`, `core_gpu_fp32`) and caches labels and centroids.
  A fit that ran on the CPU, in another precision, on another engine than emeans-rocm or on
  another rung than rocm-triton stops the stage (exit 3), writes nothing for that variant and
  removes that variant's older cached pair.
- `--stage score` (CPU only): dedup and recall for every cached GPU blocking; one record each.
  It refuses (exit 2, nothing scored) a blocking whose `corpus_sha256` is not the corpus's or
  whose cached engine/rung is not emeans-rocm/rocm-triton, and `--stage cpu` removes the
  blockings of a base whose corpus it regenerated differently.

Cache layout (`--cache`, `<base>` being the --bases value; every file is written to a temporary
name and renamed): `corpus-<base>.npz` (`x`, `pairs`) and `corpus-<base>.json` (n, n_pairs,
sha256 of x, gen_s, exact_s, drops, versions; written last), `exact-<base>.npz` (`dropped`),
`block-<base>-<variant>.npz` (`labels`, `centroids`) and `block-<base>-<variant>.json` (the fit's
meta and versions, written after its npz: a json means a complete pair).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
import uuid
from pathlib import Path

import numpy as np

import engines
import machine

REPO = Path(__file__).resolve().parent.parent
TEST_FILE = REPO / "emeans-server" / "tests" / "test_dedup_recall.py"

THRESHOLD = 0.95
NEIGHBOURS = 16
SIZE = 50
EPOCHS = 5
SEED = 1234
UNUSED = 0.1
PAIR_FRACTION = 0.075
GPU_VARIANTS = {
    "core_gpu_bf16": "bf16",
    "core_gpu_bf16_centered": "bf16-centered",
    "core_gpu_fp32": "fp32",
}
META_KEYS = (
    "rung",
    "backend_detail",
    "engine",
    "emeans_rocm_version",
    "memory_estimate_bytes",
)


def _load_corpus_module():
    """Import the test module without pytest: only the decorators are stubbed."""
    stub = types.ModuleType("pytest")

    def _identity(*a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return lambda f: f

    stub.fixture = _identity
    stub.mark = types.SimpleNamespace(slow=_identity, parametrize=_identity, gpu=_identity)
    had = sys.modules.get("pytest")
    sys.modules["pytest"] = stub
    try:
        spec = importlib.util.spec_from_file_location("lc_corpus", TEST_FILE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if had is None:
            del sys.modules["pytest"]
        else:
            sys.modules["pytest"] = had
    return mod


def _atomic_write(path: Path, write, mode: str = "wb") -> None:
    """Write through a temporary name in the same directory, flush it to disk, then rename; the
    temporary file is removed if the write fails."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open(mode) as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _save_npz(path: Path, **arrays) -> None:
    _atomic_write(path, lambda fh: np.savez(fh, **arrays))


def _save_json(path: Path, obj: dict) -> None:
    _atomic_write(path, lambda fh: fh.write(json.dumps(obj, indent=1) + "\n"), mode="w")


def sha256_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def corpus_paths(cache: Path, base: int) -> tuple[Path, Path, Path]:
    return cache / f"corpus-{base}.npz", cache / f"corpus-{base}.json", cache / f"exact-{base}.npz"


def block_paths(cache: Path, base: int, variant: str) -> tuple[Path, Path]:
    return cache / f"block-{base}-{variant}.npz", cache / f"block-{base}-{variant}.json"


def _bases(args) -> list[int]:
    return [int(v) for v in args.bases.split(",")]


def _k(n: int) -> int:
    return -(-n // SIZE)


def _agree(x: np.ndarray, labels: np.ndarray, cents: np.ndarray) -> float:
    """Share of labels equal to the FP32 argmax over the centroids, computed in blocks."""
    c = np.ascontiguousarray(cents, dtype=np.float32)
    ref = np.empty(len(x), dtype=np.int64)
    for b0 in range(0, len(x), 4096):
        ref[b0 : b0 + 4096] = (x[b0 : b0 + 4096] @ c.T).argmax(1)
    return float((ref == np.asarray(labels, dtype=np.int64)).mean())


def _score(x: np.ndarray, exact_dropped: set[int], labels, cents) -> dict:
    from emeans_server.core.dedup import dedup_hybrid

    t0 = time.perf_counter()
    _hk, hd = dedup_hybrid(x, THRESHOLD, labels, cents, NEIGHBOURS)
    hyb_s = time.perf_counter() - t0
    x64 = x.astype(np.float64)
    false_drops = sum(1 for j, (r, _s) in hd.items() if float(x64[j] @ x64[r]) < THRESHOLD - 1e-6)
    return {
        "hybrid_drops": len(hd),
        "recall": len(set(hd) & exact_dropped) / max(1, len(exact_dropped)),
        "agree": _agree(x, labels, cents),
        "false_drops": false_drops,
        "hybrid_dedup_s": hyb_s,
    }


def _record(base: int, meta: dict, variant: str, corpus_seed: int) -> dict:
    n = meta["n"]
    return {
        "n": n,
        "base_rows": base,
        "pairs": meta["n_pairs"],
        "variant": variant,
        "k": _k(n),
        "cluster_size": SIZE,
        "neighbours": NEIGHBOURS,
        "threshold": THRESHOLD,
        "epochs": EPOCHS,
        "seed": SEED,
        "corpus_seed": corpus_seed,
        "unused_threshold": UNUSED,
        "exact_drops": meta["drops"],
        "exact_cpu_s": meta["exact_s"],
    }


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


def _drop_variant(cache: Path, base: int, variant: str) -> None:
    """Remove a variant's cached blocking pair, the json first: a json means a complete pair."""
    npz, js = block_paths(cache, base, variant)
    js.unlink(missing_ok=True)
    npz.unlink(missing_ok=True)


def _drop_stale_blockings(cache: Path, base: int, sha256: str) -> None:
    """Remove cached GPU blockings of `base` that were fitted on another corpus."""
    for variant in GPU_VARIANTS:
        _npz, js = block_paths(cache, base, variant)
        stale = not js.is_file()
        if js.is_file():
            stale = json.loads(js.read_text()).get("corpus_sha256") != sha256
        if stale:
            _drop_variant(cache, base, variant)


def check_blockings(cache: Path, bases: list[int]) -> list[str]:
    """Problems with the complete cached GPU blockings: fitted on another corpus, wrong size, not
    an emeans-rocm rocm-triton fit, wrong backend or precision, or written by different block-gpu
    runs. Only GPU_VARIANTS are checked, so the CPU variant, which is never cached as a blocking,
    is exempt by construction."""
    problems = []
    run_ids = set()
    for base in bases:
        _cpath, jpath, _epath = corpus_paths(cache, base)
        meta = json.loads(jpath.read_text())
        for variant, precision in GPU_VARIANTS.items():
            npz, js = block_paths(cache, base, variant)
            if not js.is_file() or not npz.is_file():
                continue
            block = json.loads(js.read_text())
            if block.get("corpus_sha256") != meta.get("sha256"):
                problems.append(f"base={base} {variant}: {js} was fitted on another corpus")
            elif len(np.load(npz)["labels"]) != meta["n"]:
                problems.append(f"base={base} {variant}: {npz} has not {meta['n']} labels")
            else:
                try:
                    engines.require_rocm_engine(block)
                except engines.GpuFallbackRefused as exc:
                    problems.append(f"base={base} {variant}: {js} {exc}")
                if block.get("backend") != "gpu":
                    problems.append(
                        f"base={base} {variant}: {js} ran on backend {block.get('backend')!r}, "
                        "not gpu"
                    )
                if block.get("precision") != precision:
                    problems.append(
                        f"base={base} {variant}: {js} has precision {block.get('precision')!r}, "
                        f"expected {precision!r}"
                    )
                if block.get("run_id"):
                    run_ids.add(block["run_id"])
                else:
                    problems.append(
                        f"base={base} {variant}: {js} has no run id (written by an older block-gpu)"
                    )
    if len(run_ids) > 1:
        problems.append(
            f"cached GPU blockings come from different block-gpu runs ({sorted(run_ids)}); "
            "mixed stacks would share one table"
        )
    return problems


def stage_cpu(args) -> int:
    from emeans_server.core.cluster import cluster
    from emeans_server.core.dedup import dedup_exact

    mod = _load_corpus_module()
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    info, vers = machine.machine_info(), machine.versions()
    for base in _bases(args):
        cpath, jpath, epath = corpus_paths(cache, base)
        t0 = time.perf_counter()
        x, pairs = mod.make_low_contrast(
            args.corpus_seed, n=base, n_pairs=int(base * PAIR_FRACTION)
        )
        x = np.ascontiguousarray(x, dtype=np.float32)
        gen_s = time.perf_counter() - t0
        _save_npz(cpath, x=x, pairs=np.asarray(pairs, dtype=np.int64))
        t0 = time.perf_counter()
        _ek, ed = dedup_exact(x, THRESHOLD)
        exact_s = time.perf_counter() - t0
        _save_npz(epath, dropped=np.asarray(sorted(ed), dtype=np.int64))
        meta = {
            "base": base,
            "n": len(x),
            "n_pairs": int(pairs),
            "corpus_seed": args.corpus_seed,
            "sha256": sha256_array(x),
            "gen_s": gen_s,
            "exact_s": exact_s,
            "drops": len(ed),
            "versions": vers,
        }
        _save_json(jpath, meta)
        _drop_stale_blockings(cache, base, meta["sha256"])
        print(
            f"n={len(x)} pairs={pairs} exact_drops={len(ed)} gen {gen_s:.0f}s exact {exact_s:.1f}s"
        )

        k = _k(len(x))
        t0 = time.perf_counter()
        res = cluster(x, k, seed=SEED, nepochs=EPOCHS, unused_threshold=UNUSED)
        wall_s = time.perf_counter() - t0
        scored = _score(x, set(ed), res.labels, res.centroids)
        rec = {
            **_record(base, meta, "core_cpu", args.corpus_seed),
            **scored,
            "train_s": res.train_ms / 1e3,
            "cluster_wall_s": wall_s,
            "peak_gpu_bytes": None,
            "stage": "cpu",
            "machine": info,
            "versions": vers,
        }
        _append(out, rec)
        print(
            f"  core_cpu: recall {rec['recall']:.3f} agree {rec['agree']:.3f} "
            f"train {rec['train_s']:.2f}s hybrid {rec['hybrid_dedup_s']:.1f}s "
            f"false_drops {rec['false_drops']}",
            flush=True,
        )
    return 0


def check_corpus(cache: Path, bases: list[int], need_exact: bool) -> list[str]:
    """Problems with the cached corpora (missing files, x not matching its sha256)."""
    problems = []
    for base in bases:
        cpath, jpath, epath = corpus_paths(cache, base)
        need = [cpath, jpath] + ([epath] if need_exact else [])
        missing = [p for p in need if not p.is_file()]
        if missing:
            problems += [f"base={base}: {p} missing" for p in missing]
            continue
        meta = json.loads(jpath.read_text())
        if sha256_array(np.load(cpath)["x"]) != meta.get("sha256"):
            problems.append(f"base={base}: x in {cpath} does not match the sha256 in {jpath}")
    return problems


def _refuse(problems: list[str], what: str) -> int:
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    print(f"error: run --stage cpu first; {what}", file=sys.stderr)
    return 2


def _fit(emeans_core, x, k, precision):
    return emeans_core.fit(
        x,
        k,
        spherical=True,
        device="gpu",
        precision=precision,
        init="sample",
        nepochs=EPOCHS,
        seed=SEED,
        unused_threshold=UNUSED,
        cpu_fallback=False,
    )


def stage_block_gpu(args) -> int:
    cache = Path(args.cache)
    bases = _bases(args)
    problems = check_corpus(cache, bases, need_exact=False)
    if problems:
        return _refuse(problems, "the GPU was not touched")

    import emeans_core
    import torch

    vers = {
        **machine.versions(),
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
    }
    run_id = uuid.uuid4().hex
    for base in bases:
        cpath, jpath, _ = corpus_paths(cache, base)
        x = np.ascontiguousarray(np.load(cpath)["x"], dtype=np.float32)
        n = len(x)
        k = _k(n)
        for variant, precision in GPU_VARIANTS.items():
            _fit(emeans_core, x[: min(n, 4096)], min(k, 64), precision)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            res = _fit(emeans_core, x, k, precision)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            if res.backend != "gpu" or res.precision != precision:
                print(
                    f"error: base={base} {variant}: requested gpu/{precision}, ran "
                    f"{res.backend}/{res.precision}; stopping, nothing written and the older "
                    "cached blocking removed for this variant",
                    file=sys.stderr,
                )
                _drop_variant(cache, base, variant)
                return 3
            try:
                engines.require_rocm_engine(res.info)
            except engines.GpuFallbackRefused as exc:
                print(
                    f"error: base={base} {variant}: {exc}; stopping, nothing written and the "
                    "older cached blocking removed for this variant",
                    file=sys.stderr,
                )
                _drop_variant(cache, base, variant)
                return 3
            info = res.info
            meta = {
                "base": base,
                "n": n,
                "k": k,
                "variant": variant,
                "run_id": run_id,
                "precision": res.precision,
                "backend": res.backend,
                "train_s": info["train_ns"] / 1e9,
                "wall_s": wall_s,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                **{key: info.get(key) for key in META_KEYS},
                "corpus_sha256": json.loads(jpath.read_text())["sha256"],
                "versions": vers,
            }
            npz, js = block_paths(cache, base, variant)
            _drop_variant(cache, base, variant)
            _save_npz(
                npz,
                labels=np.asarray(res.labels, dtype=np.int64),
                centroids=np.ascontiguousarray(res.centroids, dtype=np.float32),
            )
            _save_json(js, meta)
            del res
            torch.cuda.empty_cache()
            print(
                f"base={base} {variant}: train {meta['train_s']:.2f}s wall {wall_s:.2f}s "
                f"rung {meta['rung']} peak {meta['peak_allocated_bytes'] / 1e9:.2f} GB",
                flush=True,
            )
    return 0


def stage_score(args) -> int:
    cache, out = Path(args.cache), Path(args.out)
    bases = _bases(args)
    problems = check_corpus(cache, bases, need_exact=True)
    if problems:
        return _refuse(problems, "nothing scored")
    problems = check_blockings(cache, bases)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        print("error: run --stage block-gpu again on this corpus; nothing scored", file=sys.stderr)
        return 2
    info, vers = machine.machine_info(), machine.versions()
    for base in bases:
        cpath, jpath, epath = corpus_paths(cache, base)
        x = np.ascontiguousarray(np.load(cpath)["x"], dtype=np.float32)
        meta = json.loads(jpath.read_text())
        exact = {int(j) for j in np.load(epath)["dropped"]}
        for variant in GPU_VARIANTS:
            npz, js = block_paths(cache, base, variant)
            if not js.is_file() or not npz.is_file():
                print(f"base={base} {variant}: no complete blocking in the cache, skipped")
                continue
            bmeta = json.loads(js.read_text())
            z = np.load(npz)
            scored = _score(x, exact, z["labels"], z["centroids"])
            rec = {
                **_record(base, meta, variant, meta.get("corpus_seed", args.corpus_seed)),
                **scored,
                "train_s": bmeta["train_s"],
                "fit_wall_s": bmeta["wall_s"],
                "precision": bmeta["precision"],
                "backend": bmeta["backend"],
                **{key: bmeta.get(key) for key in META_KEYS},
                "peak_gpu_bytes": bmeta["peak_allocated_bytes"],
                "peak_reserved_bytes": bmeta["peak_reserved_bytes"],
                "stage": "score",
                "machine": info,
                "versions": bmeta["versions"],
                "score_versions": vers,
            }
            _append(out, rec)
            print(
                f"base={base} {variant}: recall {rec['recall']:.3f} agree {rec['agree']:.3f} "
                f"hybrid {rec['hybrid_dedup_s']:.1f}s false_drops {rec['false_drops']}",
                flush=True,
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["cpu", "block-gpu", "score"], required=True)
    p.add_argument("--bases", default="20000,50000,100000,200000", help="base rows (n)")
    p.add_argument("--corpus-seed", type=int, default=0)
    p.add_argument("--cache", default=".cache/gpu_recall")
    p.add_argument("--out", default=None, help="records file (stages cpu and score)")
    args = p.parse_args(argv)
    if args.stage == "block-gpu":
        return stage_block_gpu(args)
    if not args.out:
        p.error(f"--stage {args.stage} needs --out")
    return stage_cpu(args) if args.stage == "cpu" else stage_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
