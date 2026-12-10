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
  It refuses (exit 2, nothing scored): a blocking whose `corpus_sha256` is not the corpus's or
  that has the wrong label count; one whose engine/rung is not emeans-rocm/rocm-triton; one whose
  backend is not gpu or whose precision is wrong; one whose k or fit constants (epochs, seed,
  unused threshold, cluster size) are not the script's (jsons written before the constants were
  recorded are trusted only while the script's constants equal LEGACY_CONSTANTS); an incomplete
  blocking (an npz or a json without the other) or an unreadable npz; blockings from different
  block-gpu runs (every invocation stamps a `run_id`; jsons without one form one legacy group);
  and blockings from different stacks (versions of emeans-core, emeans-rocm, torch, Triton, HIP,
  faiss-cpu, the GPU, or the engine, backend detail and emeans-rocm version). `--stage cpu`
  removes the blockings of a base whose corpus it regenerated differently.

Cache layout (`--cache`, `<base>` being the --bases value; every file is written to a temporary
name and renamed): `corpus-<base>.npz` (`x`, `pairs`) and `corpus-<base>.json` (n, n_pairs,
sha256 of x, gen_s, exact_s, drops, versions; written last), `exact-<base>.npz` (`dropped`),
`block-<base>-<variant>.npz` (`labels`, `centroids`) and `block-<base>-<variant>.json` (the fit's
meta, run_id, fit constants and versions, written after its npz: a json means a complete pair).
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
import zipfile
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
# The fit constants a block json records next to k; check_blockings compares them with these.
FIT_CONSTANTS = {"epochs": EPOCHS, "seed": SEED, "unused_threshold": UNUSED, "cluster_size": SIZE}
# The fit constants of the v1.1 cache, read from every record of results/v1.1/gpu_recall.jsonl
# (equal to the script's at v1.1). Block jsons written before the constants were recorded are
# trusted only while the script still uses these values.
LEGACY_CONSTANTS = {"epochs": 5, "seed": 1234, "unused_threshold": 0.1, "cluster_size": 50}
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


def _record(base: int, meta: dict, variant: str, corpus_seed: int, constants: dict, k: int) -> dict:
    """The record's fit constants are the ones the blocking was fitted with."""
    n = meta["n"]
    return {
        "n": n,
        "base_rows": base,
        "pairs": meta["n_pairs"],
        "variant": variant,
        "k": k,
        "cluster_size": constants["cluster_size"],
        "neighbours": NEIGHBOURS,
        "threshold": THRESHOLD,
        "epochs": constants["epochs"],
        "seed": constants["seed"],
        "corpus_seed": corpus_seed,
        "unused_threshold": constants["unused_threshold"],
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


def _read_npz(path: Path, *keys: str) -> tuple[list | None, str | None]:
    """The arrays `keys` of an npz copied into memory, or (None, the reason it cannot be read)."""
    try:
        with np.load(path) as z:
            return [np.array(z[key]) for key in keys], None
    except (zipfile.BadZipFile, KeyError, ValueError, OSError, EOFError) as exc:
        return None, f"cannot read {path}: {exc}"


def check_blockings(
    cache: Path, bases: list[int], corpus_meta: dict[int, dict] | None = None
) -> tuple[list[str], dict[tuple[int, str], dict]]:
    """Problems with the cached GPU blockings, and the blockings read, as
    {(base, variant): {"meta", "labels", "centroids", "constants"}}.

    A problem is: an incomplete blocking (npz or json alone); one whose npz cannot be read; one
    fitted on another corpus (checked before the npz is opened); one with the wrong label count;
    one that is not an emeans-rocm rocm-triton fit; the wrong backend or precision; a k other than
    the script's, or fit constants (epochs, seed, unused threshold, cluster size) other than the
    script's; complete blockings from different block-gpu runs (jsons without a run id form one
    legacy group); and complete blockings from different stacks (see machine.STACK_KEYS). Jsons
    written before the constants were recorded (the v1.1 cache) lack them: each missing constant
    is taken as its LEGACY_CONSTANTS value, accepted only while the script's constant is the same,
    and "constants" holds the values the blocking was fitted with. `corpus_meta` maps a base to
    its corpus json already read; a base missing from it is read here. Each json and npz is read
    once and the checks run on that copy, which is also what the caller scores. Only GPU_VARIANTS
    are checked, so the CPU variant, which is never cached as a blocking, is exempt by
    construction."""
    problems: list[str] = []
    loaded: dict[tuple[int, str], dict] = {}
    stacks: dict[tuple, list[str]] = {}
    runs: dict[str | None, list[str]] = {}
    for base in bases:
        meta = (corpus_meta or {}).get(base)
        if meta is None:
            meta = json.loads(corpus_paths(cache, base)[1].read_text())
        for variant, precision in GPU_VARIANTS.items():
            npz, js = block_paths(cache, base, variant)
            if npz.is_file() != js.is_file():
                lone, other = (npz, js) if npz.is_file() else (js, npz)
                problems.append(
                    f"base={base} {variant}: incomplete blocking ({lone} without its "
                    f"{other.suffix[1:]}); run --stage block-gpu again"
                )
                continue
            if not js.is_file():
                continue
            block = json.loads(js.read_text())
            before = len(problems)
            if block.get("corpus_sha256") != meta.get("sha256"):
                problems.append(f"base={base} {variant}: {js} was fitted on another corpus")
                continue
            arrays, why = _read_npz(npz, "labels", "centroids")
            if arrays is None:
                problems.append(f"base={base} {variant}: {why}; run --stage block-gpu again")
                continue
            labels, cents = arrays
            if len(labels) != meta["n"]:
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
                if block.get("k") != _k(meta["n"]):
                    problems.append(
                        f"base={base} {variant}: {js} has k {block.get('k')!r}, expected "
                        f"{_k(meta['n'])}"
                    )
                for key, value in FIT_CONSTANTS.items():
                    if key in block:
                        if block[key] != value:
                            problems.append(
                                f"base={base} {variant}: {js} has {key} {block[key]!r}, "
                                f"expected {value!r}"
                            )
                    elif value != LEGACY_CONSTANTS[key]:
                        problems.append(
                            f"base={base} {variant}: {js} predates recorded fit constants and "
                            f"was fitted with {key} {LEGACY_CONSTANTS[key]!r}, the script now "
                            f"uses {value!r}; run --stage block-gpu again"
                        )
            if len(problems) == before:
                constants = {key: block.get(key, LEGACY_CONSTANTS[key]) for key in FIT_CONSTANTS}
                loaded[(base, variant)] = {
                    "meta": block,
                    "labels": labels,
                    "centroids": cents,
                    "constants": constants,
                }
                label = f"base={base} {variant}"
                stacks.setdefault(machine.stack_of(block), []).append(label)
                runs.setdefault(block.get("run_id"), []).append(label)
    affected = ",".join(str(b) for b in sorted({b for b, _v in loaded}))
    redo = (
        f"run --stage block-gpu once with --bases {affected} so every blocking comes from one "
        "run and stack, then score into a fresh --out"
    )
    if len(runs) > 1:
        named = "; ".join(
            f"{'run ' + str(run) if run else 'legacy (no run id)'} ({', '.join(rows)})"
            for run, rows in runs.items()
        )
        problems.append(f"cached GPU blockings come from different block-gpu runs: {named}; {redo}")
    if len(stacks) > 1:
        problems.append(
            "cached GPU blockings come from different stacks: "
            f"{machine.describe_stacks(stacks)}; {redo}"
        )
    return problems, loaded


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
            **_record(base, meta, "core_cpu", args.corpus_seed, FIT_CONSTANTS, _k(len(x))),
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


def check_corpus(
    cache: Path, bases: list[int], need_exact: bool
) -> tuple[list[str], dict[int, dict]]:
    """Problems with the cached corpora (missing or unreadable files, x not matching its sha256),
    and the corpora read, as {base: {"x", "meta", "exact"}} (exact is the set of rows exact dedup
    drops, None when not needed). Each file is read once; only bases without problems are
    returned."""
    problems: list[str] = []
    corpora: dict[int, dict] = {}
    for base in bases:
        cpath, jpath, epath = corpus_paths(cache, base)
        need = [cpath, jpath] + ([epath] if need_exact else [])
        missing = [p for p in need if not p.is_file()]
        if missing:
            problems += [f"base={base}: {p} missing" for p in missing]
            continue
        meta = json.loads(jpath.read_text())
        arrays, why = _read_npz(cpath, "x")
        if arrays is None:
            problems.append(f"base={base}: {why}")
            continue
        x = np.ascontiguousarray(arrays[0], dtype=np.float32)
        if sha256_array(x) != meta.get("sha256"):
            problems.append(f"base={base}: x in {cpath} does not match the sha256 in {jpath}")
            continue
        exact = None
        if need_exact:
            arrays, why = _read_npz(epath, "dropped")
            if arrays is None:
                problems.append(f"base={base}: {why}")
                continue
            exact = {int(j) for j in arrays[0]}
        corpora[base] = {"x": x, "meta": meta, "exact": exact}
    return problems, corpora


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
    problems, corpora = check_corpus(cache, bases, need_exact=False)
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
        x = corpora[base]["x"]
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
                **FIT_CONSTANTS,
                "variant": variant,
                "run_id": run_id,
                "precision": res.precision,
                "backend": res.backend,
                "train_s": info["train_ns"] / 1e9,
                "wall_s": wall_s,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                **{key: info.get(key) for key in META_KEYS},
                "corpus_sha256": corpora[base]["meta"]["sha256"],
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
    problems, corpora = check_corpus(cache, bases, need_exact=True)
    if problems:
        return _refuse(problems, "nothing scored")
    problems, loaded = check_blockings(cache, bases, {b: c["meta"] for b, c in corpora.items()})
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        print("error: run --stage block-gpu again on this corpus; nothing scored", file=sys.stderr)
        return 2
    info, vers = machine.machine_info(), machine.versions()
    for base in bases:
        x, meta, exact = (corpora[base][key] for key in ("x", "meta", "exact"))
        for variant in GPU_VARIANTS:
            block = loaded.get((base, variant))
            if block is None:
                print(f"base={base} {variant}: no complete blocking in the cache, skipped")
                continue
            bmeta = block["meta"]
            scored = _score(x, exact, block["labels"], block["centroids"])
            rec = {
                **_record(
                    base,
                    meta,
                    variant,
                    meta.get("corpus_seed", args.corpus_seed),
                    block["constants"],
                    bmeta["k"],
                ),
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
