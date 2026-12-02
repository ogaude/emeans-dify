"""Turn benchmark JSONL records into a markdown results page and README section."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LABELS = {
    "emeans_cpu": "e-means (CPU)",
    "lloyd_sklearn": "Lloyd's (scikit-learn)",
    "lloyd_faiss": "Lloyd's (faiss)",
    "emeans_rocm_bf16c": "e-means ROCm (centered BF16)",
    "emeans_rocm_fp32": "e-means ROCm (FP32)",
}
ENGINE_ORDER = list(LABELS)
REGIME_TITLES = {
    "size50": "Cluster count k = ceil(N / 50)",
    "fixed100": "Cluster count k = 100",
}
START = "<!-- bench:start -->"
END = "<!-- bench:end -->"


def load(paths: list[str]) -> list[dict]:
    recs: list[dict] = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    return recs


def _is_dedup(rec: dict) -> bool:
    return "gpu_exact_s" in rec


def _is_rerank(rec: dict) -> bool:
    return rec.get("kind") in ("rerank", "embed_only")


def _is_pipeline(rec: dict) -> bool:
    return "endpoint" in rec and "ms" in rec


def _is_clustering(rec: dict) -> bool:
    # Positive match: a run.py grid cell. Anything else (for example gpu_recall.py or
    # latency_dify.py records) is not clustering and must not be rendered as such.
    return "k_regime" in rec and "engine" in rec and "status" in rec


def unknown_records(recs: list[dict]) -> list[int]:
    """Indices of records this report cannot render (no known kind)."""
    return [
        i
        for i, r in enumerate(recs)
        if not (_is_dedup(r) or _is_rerank(r) or _is_pipeline(r) or _is_clustering(r))
    ]


def _ms(v, show_zero: bool = True) -> str:
    return f"{v:.1f}" if (show_zero or v) else "-"


def render_latency(recs: list[dict]) -> str:
    """Rerank latency table: p50 per component, plus the total p95."""
    first = recs[0]
    machine = first.get("machine", {})
    out = [
        "### Diversity rerank latency (layer 1, plugin flow against live TEI and sidecar)",
        "",
        (
            f"Embedding model {first.get('model')} on TEI CPU; sidecar on CPU; "
            f"{machine.get('cpu_model')} ({machine.get('cpu_count')} threads). "
            f"p50 and p95 over {first.get('runs')} runs after {first.get('warmup')} warm-ups "
            "(nearest rank), milliseconds. `embed only` is the embedding call alone for the "
            "query and the candidates, the cost a plain retrieval would not pay."
        ),
        "",
        "| Candidates | top_n | Method | Embed p50 | Diversify p50 | Total p50 | Total p95 |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    order = sorted(
        recs,
        key=lambda r: (
            r["kind"] == "embed_only",
            r["candidates"],
            r["top_n"] or 0,
            r["method"] or "",
        ),
    )
    for r in order:
        base = r["kind"] == "embed_only"
        out.append(
            f"| {r['candidates']} | {'-' if base else r['top_n']} | "
            f"{'embed only' if base else r['method']} | {_ms(r['embed_ms']['p50'])} | "
            f"{'-' if base else _ms(r['diversify_ms']['p50'])} | {_ms(r['total_ms']['p50'])} | "
            f"{_ms(r['total_ms']['p95'])} |"
        )
    return "\n".join([*out, ""])


def render_pipeline(recs: list[dict]) -> str:
    """Sidecar /dedup (exact) and /cluster timings per document size, one row per n."""
    first = recs[0]
    machine = first.get("machine", {})
    by_n: dict[int, dict] = {}
    for r in recs:
        by_n.setdefault(r["n"], {})[r["endpoint"]] = r["ms"]
    out = [
        "### Per-document pipeline sizes (CPU sidecar)",
        "",
        (
            f"Sidecar on CPU ({machine.get('cpu_model')}, {machine.get('cpu_count')} threads), "
            f"{first.get('d')}-d embeddings. `/dedup` exact at threshold 0.95, `/cluster` with "
            f"target_cluster_size 50. Request time through HTTP including base64 transfer; "
            f"p50 and p95 over {first.get('runs')} runs after {first.get('warmup')} warm-ups, "
            "milliseconds."
        ),
        "",
        "| n | /dedup p50 | /dedup p95 | /cluster p50 | /cluster p95 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n in sorted(by_n):
        d, c = by_n[n].get("dedup_exact"), by_n[n].get("cluster")
        cells = [
            _ms(d["p50"]) if d else "-",
            _ms(d["p95"]) if d else "-",
            _ms(c["p50"]) if c else "-",
            _ms(c["p95"]) if c else "-",
        ]
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join([*out, ""])


def _kind(rec: dict) -> str:
    return "realset" if rec.get("dataset", "synthetic") != "synthetic" else "latency"


def _fmt_budget(b) -> str:
    return f"{int(b)}" if float(b).is_integer() else f"{b}"


def _status_cell(rec: dict) -> str:
    s = rec["status"]
    if s == "ok":
        return "ok"
    if s == "timeout":
        return f"timeout > {_fmt_budget(rec['budget_s'])} s"
    if s == "skipped":
        return "skipped (k >= N)"
    if s == "error":
        return f"error ({rec.get('error', 'unknown')})"
    return s


def _row(rec: dict) -> str:
    ok = rec["status"] == "ok"
    iters = str(rec["iterations"]) if ok else "-"
    wall = f"{rec['wall_s_median']:.3f}" if ok else "-"
    inertia = f"{rec['inertia_per_point']:.5f}" if ok else "-"
    label = LABELS.get(rec["engine"], rec["engine"])
    return (
        f"| {rec['n']} | {rec['k']} | {label} | {iters} | {wall} | {inertia} | "
        f"{_status_cell(rec)} |"
    )


def _table(recs: list[dict]) -> list[str]:
    head = [
        "| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]

    def order(r):
        eng = r["engine"]
        return (r["n"], ENGINE_ORDER.index(eng) if eng in ENGINE_ORDER else 99)

    return head + [_row(r) for r in sorted(recs, key=order)]


def _gb(v) -> str:
    return f"{v / 1e9:.2f}" if v is not None else "-"


def _speedup(v) -> str:
    # gpu_dedup.py writes None when the GPU time rounds to 0.
    return f"{v:.2f}x" if v is not None else "-"


def render_dedup(recs: list[dict]) -> list[str]:
    """Table of sidecar GPU exact dedup against CPU exact dedup, one row per (d, n)."""
    out = [
        "### GPU exact dedup against CPU exact dedup",
        "",
        (
            "Clustered unit rows with about 10 % near-duplicates at cosine 0.97 (seeded), "
            "threshold 0.95. Median of 3 runs after an untimed warm-up, one run at n = 200000. "
            "`dedup_exact_gpu` and `dedup_exact` are the sidecar's own functions."
        ),
        "",
        (
            "| d | n | CPU exact s | GPU exact s | Speedup | Drops (CPU / GPU) | Identical result "
            "| GPU peak GB (allocated / reserved) |"
        ),
        "|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in sorted(recs, key=lambda r: (r["d"], r["n"])):
        same = (
            "yes"
            if r["identical_kept"] and r["identical_dropped"]
            else (f"no ({r['differing_rows']} rows differ)")
        )
        out.append(
            f"| {r['d']} | {r['n']} | {r['cpu_exact_s']:.3f} | {r['gpu_exact_s']:.3f} | "
            f"{_speedup(r.get('speedup'))} | {r['cpu_drops']} / {r['gpu_drops']} | {same} | "
            f"{_gb(r['gpu_peak_allocated_bytes'])} / {_gb(r['gpu_peak_reserved_bytes'])} |"
        )
    return [*out, ""]


def _latest_per_key(recs: list[dict]) -> list[dict]:
    """Clustering cells, the last record per cell key (a resumed run re-runs error cells)."""
    latest: dict[str, dict] = {}
    for r in recs:
        if _is_clustering(r):
            latest[r.get("key") or json.dumps(r, sort_keys=True)] = r
    return list(latest.values())


def render_sections(recs: list[dict], section: str | None = None) -> str:
    out: list[str] = []
    dedup = [r for r in recs if _is_dedup(r)]
    rerank = [r for r in recs if _is_rerank(r)]
    pipeline = [r for r in recs if _is_pipeline(r)]
    recs = _latest_per_key(recs)
    for kind, title in (("latency", "Latency on synthetic data"), ("realset", "Real embeddings")):
        if section and section != kind:
            continue
        sel = [r for r in recs if _kind(r) == kind]
        tables: list[str] = []
        for regime in ("size50", "fixed100"):
            rs = [r for r in sel if r.get("k_regime") == regime]
            if not rs:
                continue
            tables += [f"**{REGIME_TITLES[regime]}**", "", *_table(rs), ""]
        if tables:  # no heading without at least one table under it
            out += [f"### {title}", "", *tables]
    if dedup and section in (None, "dedup"):
        out += render_dedup(dedup)
    if rerank and section in (None, "rerank"):
        out += render_latency(rerank).splitlines() + [""]
    if pipeline and section in (None, "pipeline"):
        out += render_pipeline(pipeline).splitlines() + [""]
    return "\n".join(out).rstrip() + "\n"


def _footer(recs: list[dict]) -> str:
    recs = _latest_per_key(recs)
    gpu_extras = [
        rep["extras"]
        for r in recs
        for rep in r.get("repeats", [])
        if isinstance(rep.get("extras"), dict) and rep["extras"].get("gpu")
    ]
    gpu_line = ""
    if gpu_extras:
        gpu_line = f"- GPU: {gpu_extras[0]['gpu']}, HIP {gpu_extras[0].get('hip')}\n"
    if not recs:
        return ""
    versions: dict[str, list[str]] = {}
    machines: list[str] = []
    for r in recs:
        # Keep every version seen per package, not only the last record's.
        for pkg, ver in r.get("versions", {}).items():
            seen = versions.setdefault(pkg, [])
            if str(ver) not in seen:
                seen.append(str(ver))
        m = r.get("machine", {})
        desc = f"{m.get('cpu_model')} ({m.get('cpu_count')} threads), git {m.get('git_sha')}"
        if desc not in machines:
            machines.append(desc)
    first = recs[0]
    gen = first.get("generator", {})
    params = first.get("params", {})
    lines = [
        "## Run details",
        "",
        f"- Versions: {', '.join(f'{k} {" / ".join(v)}' for k, v in sorted(versions.items()))}",
        f"- Machine: {'; '.join(machines)}",
        f"- Seed: {first.get('seed')}; dimension d = {first.get('d')}",
        f"- Generator: {json.dumps(gen)}",
        f"- unused_threshold: {params.get('unused_threshold')}",
        (
            f"- e-means epochs: {params.get('emeans_epochs')}; Lloyd's iterations: "
            f"{params.get('lloyd_iters')}"
        ),
        f"- Wall budget per cell: {_fmt_budget(first.get('budget_s', 0))} s",
        "",
        (
            "Inertia per point is `1 - max cosine` to the unit-normalised centroids, measured by one "
            "shared scorer for every engine. Wall time covers training only and compares different "
            "amounts of work per engine; the iteration column shows that."
        ),
    ]
    if gpu_line:
        lines.insert(4, gpu_line.rstrip("\n"))
    return "\n".join(lines) + "\n"


def render_page(recs: list[dict], section: str | None = None) -> str:
    return "# Benchmark results\n\n" + render_sections(recs, section) + "\n" + _footer(recs)


def replace_between_markers(text: str, body: str) -> str | None:
    pat = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pat.search(text):
        return None
    return pat.sub(lambda _m: f"{START}\n{body.rstrip()}\n{END}", text, count=1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="inputs", nargs="+", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--readme", default=None)
    p.add_argument(
        "--section",
        # latency: synthetic clustering wall time; rerank: the diversity plugin's rerank latency.
        choices=["latency", "realset", "dedup", "rerank", "pipeline"],
        default=None,
    )
    args = p.parse_args(argv)

    recs = load(args.inputs)
    bad = unknown_records(recs)
    if bad:
        print(
            f"error: {len(bad)} record(s) of unknown kind (first: record {bad[0] + 1} of the "
            "inputs); this report renders run.py clustering cells, gpu_dedup.py, latency.py "
            "and pipeline_sizes records only",
            file=sys.stderr,
        )
        return 2
    if args.out:
        Path(args.out).write_text(render_page(recs, args.section))
    if args.readme:
        path = Path(args.readme)
        new = replace_between_markers(path.read_text(), render_sections(recs, args.section))
        if new is None:
            print(f"error: {START} / {END} markers not found in {path}", file=sys.stderr)
            return 1
        path.write_text(new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
