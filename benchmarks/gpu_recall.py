"""Hybrid-blocking recall on the low-contrast corpus: CPU e-means against GPU variants.

Runs under a ROCm interpreter (torch + emeans-rocm + emeans-server installed). The corpus is the
`make_low_contrast` generator of emeans-server/tests/test_dedup_recall.py, loaded by file path.
For every size it blocks the corpus with each variant, runs the engine's CPU `dedup_hybrid`
(16 neighbours, threshold 0.95) and scores recall against the engine's CPU `dedup_exact`:

    recall = |hybrid dropped & exact dropped| / |exact dropped|
    agree  = share of the model's labels equal to an FP32 argmax over its own centroids

One JSON line per (n, variant) is appended to the output file. The GPU must be idle (run
scripts/gpu_idle_check.sh first).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import types
from importlib import metadata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TEST_FILE = REPO / "emeans-server" / "tests" / "test_dedup_recall.py"

THRESHOLD = 0.95
NEIGHBOURS = 16
SIZE = 50
EPOCHS = 5
SEED = 1234
UNUSED = 0.1
VARIANTS = ("cpu_numpy", "gpu_bf16_default", "gpu_bf16_centered", "gpu_fp32")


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


def _gpu_model(variant: str, xg, k: int):
    import torch
    from emeans_rocm import Emeans, QuantizedEmeans
    from emeans_rocm.quantizer import CastQuantizer

    d = xg.shape[1]
    common = {"nepochs": EPOCHS, "seed": SEED, "spherical": True, "unused_threshold": UNUSED}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if variant == "gpu_bf16_default":
        em = Emeans(d, k, **common)
    elif variant == "gpu_bf16_centered":
        q = CastQuantizer(d, torch.bfloat16, center=True)
        q.train(xg[:100_000])
        q.to(xg.device)
        em = QuantizedEmeans(d, k, quantizer=q, **common)
    elif variant == "gpu_fp32":
        em = QuantizedEmeans(d, k, quantizer=None, **common)
    else:
        raise ValueError(variant)
    em.train(xg)
    torch.cuda.synchronize()
    return em, time.perf_counter() - t0


def _block_gpu(variant: str, x: np.ndarray, k: int, warm: bool):
    import torch

    xg = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to("cuda")
    if warm:
        _gpu_model(variant, xg[: min(len(xg), 4096)], min(k, 64))
    # Per-variant peak: without a reset, max_memory_allocated() is the process-wide maximum
    # across earlier variants and sizes. The reset keeps xg (already allocated) in the peak.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    em, train_s = _gpu_model(variant, xg, k)
    out = em.assign(xg)
    labels = out[1].detach().cpu().numpy().astype(np.int64)
    cents = em.centroids.detach().float().cpu().numpy()
    cg = torch.as_tensor(cents, device="cuda")
    ref = torch.empty(len(x), dtype=torch.long, device="cuda")
    for b0 in range(0, len(x), 4096):
        ref[b0 : b0 + 4096] = (xg[b0 : b0 + 4096] @ cg.T).argmax(1)
    agree = float((ref.cpu().numpy() == labels).mean())
    peak = int(torch.cuda.max_memory_allocated())
    del xg, cg, ref, em
    torch.cuda.empty_cache()
    return labels, cents, train_s, agree, peak


def _block_cpu(x: np.ndarray, k: int):
    from faiss.contrib.e_means import NumpyEmeans

    em = NumpyEmeans(
        x.shape[1], k, nepochs=EPOCHS, seed=SEED, spherical=True, unused_threshold=UNUSED
    )
    t0 = time.perf_counter()
    em.train(x)
    t = time.perf_counter() - t0
    cents = np.ascontiguousarray(em.centroids, dtype=np.float32)
    labels = (x @ cents.T).argmax(1).astype(np.int64)
    out = em.assign(x)
    own = np.asarray(out[1]).astype(np.int64)
    agree = float((own == labels).mean())
    return own, cents, t, agree


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bases", default="20000,50000,100000,200000", help="base rows (n)")
    p.add_argument("--corpus-seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    import torch
    from emeans_server.core.dedup import dedup_exact, dedup_hybrid

    mod = _load_corpus_module()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "emeans-rocm": metadata.version("emeans-rocm"),
        "faiss-cpu": metadata.version("faiss-cpu"),
        "numpy": metadata.version("numpy"),
    }
    for base in (int(v) for v in args.bases.split(",")):
        n_pairs = int(base * 0.075)
        t0 = time.perf_counter()
        x, pairs = mod.make_low_contrast(args.corpus_seed, n=base, n_pairs=n_pairs)
        x = np.ascontiguousarray(x, dtype=np.float32)
        n = len(x)
        gen_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ek, ed = dedup_exact(x, THRESHOLD)
        exact_s = time.perf_counter() - t0
        k = -(-n // SIZE)
        print(f"n={n} pairs={pairs} exact_drops={len(ed)} gen {gen_s:.0f}s exact {exact_s:.1f}s")
        for variant in VARIANTS:
            if variant == "cpu_numpy":
                labels, cents, train_s, agree = _block_cpu(x, k)
                peak = None
            else:
                labels, cents, train_s, agree, peak = _block_gpu(variant, x, k, warm=True)
            t0 = time.perf_counter()
            _hk, hd = dedup_hybrid(x, THRESHOLD, labels, cents, NEIGHBOURS)
            hyb_s = time.perf_counter() - t0
            both = len(set(hd) & set(ed))
            false_drops = sum(
                1 for j, (r, _s) in hd.items() if float(x[j] @ x[r]) < THRESHOLD - 1e-6
            )
            rec = {
                "n": n,
                "base_rows": base,
                "pairs": pairs,
                "variant": variant,
                "k": k,
                "cluster_size": SIZE,
                "neighbours": NEIGHBOURS,
                "threshold": THRESHOLD,
                "epochs": EPOCHS,
                "seed": SEED,
                "corpus_seed": args.corpus_seed,
                "unused_threshold": UNUSED,
                "exact_drops": len(ed),
                "hybrid_drops": len(hd),
                "recall": both / max(1, len(ed)),
                "agree": agree,
                "false_drops": false_drops,
                "train_s": train_s,
                "hybrid_dedup_s": hyb_s,
                "exact_cpu_s": exact_s,
                "peak_gpu_bytes": peak,
                "versions": env,
            }
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"  {variant}: recall {rec['recall']:.3f} agree {agree:.3f} train {train_s:.2f}s "
                f"hybrid {hyb_s:.1f}s false_drops {false_drops}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
