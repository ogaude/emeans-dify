"""Layer-2 rerank latency: Dify Retrieval Testing wall time per rerank option (stdlib only).

Each call is `scripts/e2e/console.py hit-test` run as a subprocess against a local Dify stack and timed
with `time.perf_counter` around the subprocess. The figure therefore includes the interpreter start of
the console helper (identical for every option, so the differences between options cancel it), the
console API round trip, Dify's retrieval and the rerank model. It is not the latency a chat user sees.

    python3 benchmarks/latency_dify.py --dataset-id ID --out benchmarks/results/latency_dify.jsonl

No keys are read or written here; the helper reads its own session from the gitignored `.e2e/` state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "scripts" / "e2e" / "console.py"

BGE = ("langgenius/huggingface_tei/huggingface_tei", "BAAI/bge-reranker-base")
DIVERSITY = "ogaude/emeans_diversity/emeans_diversity"
CONFIGS: dict[str, tuple[str, str] | None] = {
    "none": None,
    "bge": BGE,
    "div-cluster-tei": (DIVERSITY, "div-cluster-tei"),
    "div-chain-tei": (DIVERSITY, "div-chain-tei"),
}
QUERIES = (
    "how is espresso extracted",
    "what are the health effects of caffeine",
    "where is coffee grown",
    "how are coffee beans roasted",
    "why does crema form on a shot",
)
RECORDS_RE = re.compile(r"^(\d+) records")


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile, the same rule as benchmarks/latency.py."""
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def hit_test(
    dataset_id: str, query: str, top_k: int, method: str, rerank: tuple[str, str] | None
) -> tuple[float, int]:
    """One Retrieval Testing call; returns (wall ms, records returned)."""
    cmd = [
        sys.executable,
        str(CONSOLE),
        "hit-test",
        dataset_id,
        "--query",
        query,
        "--top-k",
        str(top_k),
        "--method",
        method,
    ]
    if rerank:
        cmd += ["--rerank-provider", rerank[0], "--rerank-model", rerank[1]]
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - start) * 1000
    if proc.returncode != 0:
        raise SystemExit(f"hit-test failed ({rerank}): {(proc.stderr or proc.stdout)[-400:]}")
    match = RECORDS_RE.match(proc.stdout)
    if not match:
        raise SystemExit(f"unexpected hit-test output: {proc.stdout[:200]}")
    return wall_ms, int(match.group(1))


def measure(name: str, args: argparse.Namespace, top_k: int) -> dict:
    rerank = CONFIGS[name]
    for i in range(args.warmup):
        hit_test(args.dataset_id, QUERIES[i % len(QUERIES)], top_k, args.method, rerank)
    walls: list[float] = []
    counts: list[int] = []
    for i in range(args.runs):
        wall, count = hit_test(
            args.dataset_id, QUERIES[i % len(QUERIES)], top_k, args.method, rerank
        )
        walls.append(wall)
        counts.append(count)
    return {
        "kind": "dify_hit_test",
        "config": name,
        "rerank_provider": rerank[0] if rerank else None,
        "rerank_model": rerank[1] if rerank else None,
        "method": args.method,
        "top_k": top_k,
        "runs": args.runs,
        "warmup": args.warmup,
        "queries": len(QUERIES),
        "wall_ms": {
            "p50": round(percentile(walls, 50), 1),
            "p95": round(percentile(walls, 95), 1),
            "mean": round(statistics.fmean(walls), 1),
            "min": round(min(walls), 1),
        },
        "records_returned": {
            "median": statistics.median(counts),
            "min": min(counts),
            "max": max(counts),
        },
        "dataset": args.dataset_label,
        "dataset_id": args.dataset_id,
        "dify_version": args.dify_version,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "tei_reranker": "BAAI/bge-reranker-base",
        "tei_image": "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10",
        "load_average_start": os.getloadavg()[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--dataset-label", default="phase-3 knowledge base A")
    parser.add_argument("--dify-version", default="1.20.0")
    parser.add_argument(
        "--method", default="hybrid_search", choices=["hybrid_search", "semantic_search"]
    )
    parser.add_argument("--top-k", type=int, nargs="+", default=[3])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as handle:
        for top_k in args.top_k:
            for name in args.configs:
                record = measure(name, args, top_k)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                wall = record["wall_ms"]
                print(
                    f"top_k {top_k:2d} {name:16s} p50 {wall['p50']:8.1f} ms  p95 {wall['p95']:8.1f} ms  records {record['records_returned']['median']}"
                )


if __name__ == "__main__":
    main()
