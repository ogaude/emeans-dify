"""Rerank latency harness: the diversity plugin's own rerank flow against a live TEI and sidecar.

`rerank` times `run_rerank` (the code the plugin runs) with timing proxies around the embedding
call and the sidecar /diversify call. `pipeline` times the sidecar /dedup and /cluster endpoints
at per-document sizes. Only recipes and results are committed; texts stay under .cache/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN_DIR = HERE.parent / "plugins" / "emeans_diversity"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from emeans_diversity_lib.client import EmeansClient
from emeans_diversity_lib.config import DiversityConfig
from emeans_diversity_lib.endpoints import EmbeddingClient
from emeans_diversity_lib.flow import run_rerank
from emeans_diversity_lib.packing import pack_f32

from machine import machine_info

MODEL_ID = "BAAI/bge-small-en-v1.5"
TEI_IMAGE = "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10"
PARAGRAPHS = HERE / ".cache" / "realset" / "paragraphs.jsonl"
# Embeddings for the pipeline sizes; reused only when its .json metadata (served model, texts
# hash, seed) matches the current run.
SIZES_CACHE = HERE / ".cache" / "latency_pipeline.npy"
SEED = 1234
COMPONENTS = ("embed_ms", "diversify_ms", "total_ms")


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0..100) of a non-empty list."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def stats(values: list[float]) -> dict:
    return {"p50": round(percentile(values, 50), 3), "p95": round(percentile(values, 95), 3)}


def load_texts(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r["text"] for r in rows]


def build_grid(candidates, top_ns, methods) -> list[dict]:
    """Every diversity config, then one embed_only baseline per candidate count."""
    grid = [
        {"kind": "rerank", "candidates": c, "top_n": t, "method": m}
        for c in candidates
        for t in top_ns
        for m in methods
    ]
    grid += [
        {"kind": "embed_only", "candidates": c, "top_n": None, "method": None} for c in candidates
    ]
    return grid


class TimedEmbedder:
    def __init__(self, inner):
        self.inner = inner
        self.elapsed = 0.0

    def embed(self, texts):
        t0 = time.perf_counter()
        try:
            return self.inner.embed(texts)
        finally:
            self.elapsed += time.perf_counter() - t0


class TimedSidecar:
    def __init__(self, inner):
        self.inner = inner
        self.elapsed = 0.0

    def diversify(self, query, vectors, **kwargs):
        t0 = time.perf_counter()
        try:
            return self.inner.diversify(query, vectors, **kwargs)
        finally:
            self.elapsed += time.perf_counter() - t0


def make_config(
    sidecar_url: str, tei_url: str, method: str, timeout: float = 60.0, max_candidates: int = 1000
) -> DiversityConfig:
    return DiversityConfig(
        sidecar_url=sidecar_url,
        api_key="bench",  # placeholder; the real key lives only in the sidecar client
        embedding_protocol="tei",
        embedding_url=tei_url,
        embedding_model=None,
        embedding_api_key=None,
        method=method,
        timeout=timeout,
        max_candidates=max_candidates,
    )


def run_once(cfg, query, docs, top_n, embedder, sidecar) -> dict:
    """One timed run_rerank call; returns the per-component milliseconds."""
    timed_e, timed_s = TimedEmbedder(embedder), TimedSidecar(sidecar)
    t0 = time.perf_counter()
    outcome = run_rerank(cfg, query, docs, top_n, None, embedder=timed_e, sidecar=timed_s)
    total = time.perf_counter() - t0
    if outcome.mode != "diversified":
        raise RuntimeError(f"run_rerank returned mode {outcome.mode!r}, expected 'diversified'")
    return {
        "embed_ms": timed_e.elapsed * 1000,
        "diversify_ms": timed_s.elapsed * 1000,
        "total_ms": total * 1000,
    }


def run_embed_only(query, docs, embedder) -> dict:
    t0 = time.perf_counter()
    embedder.embed([query] + docs)
    ms = (time.perf_counter() - t0) * 1000
    return {"embed_ms": ms, "diversify_ms": 0.0, "total_ms": ms}


def bench_config(spec, texts, embedder, sidecar, sidecar_url, tei_url, runs, warmup, seed) -> dict:
    """Time one grid entry; warm-up runs are executed and discarded."""
    n = spec["candidates"]
    if len(texts) < n + 1:
        raise ValueError(
            f"{len(texts)} texts cannot give {n} candidates plus at least one query; "
            "use a larger --texts file or fewer --candidates"
        )
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)
    docs = [texts[i] for i in order[:n]]
    queries = [texts[i] for i in order[n : n + runs + warmup]]
    samples: list[dict] = []
    for i in range(runs + warmup):
        query = queries[i % len(queries)]
        if spec["kind"] == "embed_only":
            rec = run_embed_only(query, docs, embedder)
        else:
            cfg = make_config(sidecar_url, tei_url, spec["method"])
            rec = run_once(cfg, query, docs, spec["top_n"], embedder, sidecar)
        if i >= warmup:
            samples.append(rec)
    return {
        **spec,
        "runs": runs,
        "warmup": warmup,
        "seed": seed,
        **{c: stats([s[c] for s in samples]) for c in COMPONENTS},
    }


def sidecar_health(sidecar) -> dict:
    try:
        h = sidecar.health()
    except Exception as exc:  # noqa: BLE001 - a missing /health must not abort the run
        return {"error": type(exc).__name__}
    return {k: h.get(k) for k in ("status", "backend", "engines", "version") if k in h}


def run_context(sidecar, runs, warmup) -> dict:
    return {
        "model": MODEL_ID,
        "tei_image": TEI_IMAGE,
        "machine": machine_info(),
        "sidecar_health": sidecar_health(sidecar),
        "runs": runs,
        "warmup": warmup,
    }


def cmd_rerank(args) -> int:
    key = os.environ.get("EMEANS_API_KEY", "")
    if not key:
        print("error: set EMEANS_API_KEY", file=sys.stderr)
        return 1
    texts = load_texts(Path(args.texts))
    candidates = [int(x) for x in args.candidates.split(",")]
    grid = build_grid(candidates, [int(x) for x in args.top_n.split(",")], args.methods.split(","))
    biggest = max(candidates)
    if len(texts) < biggest + 1:
        print(
            f"error: {len(texts)} texts cannot give {biggest} candidates plus a query",
            file=sys.stderr,
        )
        return 1
    if len(texts) < biggest + args.runs + args.warmup:
        print(
            f"warning: only {len(texts) - biggest} distinct queries at {biggest} candidates; "
            "queries repeat",
            file=sys.stderr,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        EmbeddingClient("tei", args.tei_url, None, None, timeout=60.0) as embedder,
        EmeansClient(args.sidecar_url, key) as sidecar,
        out.open("w") as fh,
    ):
        ctx = run_context(sidecar, args.runs, args.warmup)
        ctx["model"] = record_model(args.tei_url)
        for spec in grid:
            rec = bench_config(
                spec,
                texts,
                embedder,
                sidecar,
                args.sidecar_url,
                args.tei_url,
                args.runs,
                args.warmup,
                SEED,
            )
            rec.update(ctx)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(
                f"{rec['kind']:>10} c={rec['candidates']:>3} top_n={rec['top_n']} "
                f"{rec['method']}: total p50 {rec['total_ms']['p50']:.1f} ms",
                flush=True,
            )
    return 0


def embed_texts(tei_url: str, texts: list[str]):
    import numpy as np

    out = []
    for start in range(0, len(texts), 32):
        body = json.dumps(
            {"inputs": texts[start : start + 32], "normalize": True, "truncate": True}
        ).encode()
        req = urllib.request.Request(
            tei_url.rstrip("/") + "/embed", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            out.extend(json.loads(resp.read()))
    return np.asarray(out, dtype=np.float32)


def tei_model_id(tei_url: str) -> str | None:
    """The model TEI actually serves (GET /info), or None when it cannot be read."""
    try:
        with urllib.request.urlopen(tei_url.rstrip("/") + "/info", timeout=30) as resp:
            model = json.loads(resp.read()).get("model_id")
    except Exception:  # noqa: BLE001 - unknown model just disables cache reuse
        return None
    return model if isinstance(model, str) and model else None


def record_model(tei_url: str) -> str:
    """The model id to record: what TEI serves, or MODEL_ID (with a warning) if /info fails."""
    served = tei_model_id(tei_url)
    if served is None:
        print(
            f"warning: cannot read {tei_url.rstrip('/')}/info; recording model {MODEL_ID}",
            file=sys.stderr,
        )
        return MODEL_ID
    return served


def cache_meta(texts_path: Path, model_id: str | None) -> dict:
    return {
        "model_id": model_id,
        "texts_sha256": hashlib.sha256(texts_path.read_bytes()).hexdigest(),
        "seed": SEED,
    }


def pipeline_embeddings(texts_path: Path, tei_url: str, need: int, cache: Path = SIZES_CACHE):
    """Return (embeddings, served model id), reusing the cache only for the same model and texts."""
    import numpy as np

    model_id = tei_model_id(tei_url)
    meta = cache_meta(texts_path, model_id)
    meta_path = cache.with_suffix(".json")
    if model_id is not None and cache.exists() and meta_path.exists():
        try:
            same = json.loads(meta_path.read_text()) == meta
        except ValueError:
            same = False
        if same and len(np.load(cache, mmap_mode="r")) >= need:
            return np.load(cache), model_id
    texts = load_texts(texts_path)
    if len(texts) < need:
        raise ValueError(f"{len(texts)} texts cannot give n={need}; use a larger --texts file")
    order = list(range(len(texts)))
    random.Random(SEED).shuffle(order)
    emb = embed_texts(tei_url, [texts[i] for i in order[:need]])
    if len(emb) != need:
        raise ValueError(f"TEI returned {len(emb)} embeddings for {need} texts")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    if model_id is not None:
        meta_path.write_text(json.dumps(meta) + "\n")
    else:
        meta_path.unlink(missing_ok=True)
    return emb, model_id


def time_calls(fn, runs: int, warmup: int) -> list[float]:
    ms: list[float] = []
    for i in range(runs + warmup):
        t0 = time.perf_counter()
        fn()
        if i >= warmup:
            ms.append((time.perf_counter() - t0) * 1000)
    return ms


def cmd_pipeline(args) -> int:
    key = os.environ.get("EMEANS_API_KEY", "")
    if not key:
        print("error: set EMEANS_API_KEY", file=sys.stderr)
        return 1
    sizes = [int(x) for x in args.sizes.split(",")]
    need = max(sizes)
    n_texts = len(load_texts(Path(args.texts)))
    if n_texts < need:
        print(
            f"error: {n_texts} texts cannot give n={need}; use a larger --texts file",
            file=sys.stderr,
        )
        return 1
    emb, served = pipeline_embeddings(Path(args.texts), args.tei_url, need)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with EmeansClient(args.sidecar_url, key) as sidecar, out.open("w") as fh:
        ctx = run_context(sidecar, args.runs, args.warmup)
        if served:
            ctx["model"] = served
        for n in sizes:
            rows = emb[:n]
            if len(rows) != n:
                raise RuntimeError(f"have {len(rows)} embeddings, size n={n} needs {n}")
            packed = pack_f32(rows.tolist())
            calls = {
                "dedup_exact": lambda p=packed: sidecar.dedup(p, 0.95, method="exact"),
                "cluster": lambda p=packed: sidecar.cluster(p, target_cluster_size=50),
            }
            for endpoint, fn in calls.items():
                ms = time_calls(fn, args.runs, args.warmup)
                rec = {
                    "endpoint": endpoint,
                    "n": len(rows),
                    "d": int(emb.shape[1]),
                    "threshold": 0.95 if endpoint == "dedup_exact" else None,
                    "target_cluster_size": 50 if endpoint == "cluster" else None,
                    "ms": stats(ms),
                    "seed": SEED,
                    **ctx,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"{endpoint} n={n}: p50 {rec['ms']['p50']:.1f} ms", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tei-url", default="http://127.0.0.1:18082")
    p.add_argument("--sidecar-url", default="http://127.0.0.1:18000")
    p.add_argument("--texts", default=str(PARAGRAPHS))
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", required=True)
    p.add_argument("--candidates", default="10,25,50,100")
    p.add_argument("--top-n", default="3,5")
    p.add_argument("--methods", default="cluster,mmr")
    p.add_argument("--sizes", default="100,500,1000,2000")
    p.add_argument("cmd", nargs="?", choices=["rerank", "pipeline"], default="rerank")
    args = p.parse_args(argv)
    return cmd_pipeline(args) if args.cmd == "pipeline" else cmd_rerank(args)


if __name__ == "__main__":
    raise SystemExit(main())
