"""Turn benchmark JSONL records into a markdown results page and README section."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import machine

LABELS = {
    "emeans_core_cpu": "e-means (emeans-core, CPU)",
    "lloyd_sklearn": "Lloyd's (scikit-learn)",
    "lloyd_faiss": "Lloyd's (faiss)",
    "emeans_core_gpu_bf16c": "e-means (emeans-core, GPU, centered BF16)",
    "emeans_core_gpu_fp32": "e-means (emeans-core, GPU, FP32)",
    # v1.0 engine keys (faiss NumpyEmeans on the CPU, emeans-rocm called directly on the GPU).
    "emeans_cpu": "e-means (CPU)",
    "emeans_rocm_bf16c": "e-means ROCm (centered BF16)",
    "emeans_rocm_fp32": "e-means ROCm (FP32)",
}
ENGINE_ORDER = list(LABELS)
# gpu_recall.py blocking variants: v1.1 (emeans-core) first, then v1.0.
RECALL_LABELS = {
    "core_cpu": "e-means (emeans-core, CPU)",
    "core_gpu_bf16": "e-means (emeans-core, GPU, BF16)",
    "core_gpu_bf16_centered": "e-means (emeans-core, GPU, centered BF16)",
    "core_gpu_fp32": "e-means (emeans-core, GPU, FP32)",
    "cpu_numpy": "e-means (faiss NumpyEmeans, CPU)",
    "gpu_bf16_default": "e-means ROCm (BF16)",
    "gpu_bf16_centered": "e-means ROCm (centered BF16)",
    "gpu_fp32": "e-means ROCm (FP32)",
}
RECALL_ORDER = list(RECALL_LABELS)
V11_HEADING = "## v1.1 results (emeans-core)"
V10_HEADING = "## v1.0 results (history)"
V10_INTRO = (
    "These rows were measured with the v1.0 code: faiss `NumpyEmeans` on the CPU and "
    "emeans-rocm 0.2.11 called directly on the GPU. The sidecar no longer runs that code; the "
    "rows are kept as history and are not comparable cell for cell with the v1.1 rows. GPU peak "
    "memory in particular measures different work: the v1.0 peak covers the upload and the "
    "training, the v1.1 peak the whole emeans-core fit, which adds an FP32 labelling pass over "
    "every row."
)
REGIME_TITLES = {
    "size50": "Cluster count k = ceil(N / 50)",
    "fixed100": "Cluster count k = 100",
}
START = "<!-- bench:start -->"
END = "<!-- bench:end -->"


def load(paths: list[str]) -> list[dict]:
    """Every record of the files; ValueError naming file and line on an unparsable line."""
    recs: list[dict] = []
    for p in paths:
        for lineno, line in enumerate(Path(p).read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                recs.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(
                    f"{p}:{lineno}: not a JSON record ({exc.msg}); a run killed mid-write leaves "
                    "a truncated line: remove that line (run.py --resume runs its cell again)"
                ) from None
    return recs


def _is_dedup(rec: dict) -> bool:
    return "gpu_exact_s" in rec


def _is_rerank(rec: dict) -> bool:
    return rec.get("kind") in ("rerank", "embed_only")


def _is_pipeline(rec: dict) -> bool:
    return "endpoint" in rec and "ms" in rec


def _is_recall(rec: dict) -> bool:
    return "variant" in rec and "recall" in rec


def _is_dedup_cpu(rec: dict) -> bool:
    return rec.get("kind") == "dedup_cpu"


def _is_clustering(rec: dict) -> bool:
    # Positive match: a run.py grid cell. Anything else (for example gpu_recall.py or
    # latency_dify.py records) is not clustering and must not be rendered as such.
    return "k_regime" in rec and "engine" in rec and "status" in rec


def unknown_records(recs: list[dict]) -> list[int]:
    """Indices of records this report cannot render (no known kind)."""
    return [
        i
        for i, r in enumerate(recs)
        if not (
            _is_dedup(r)
            or _is_rerank(r)
            or _is_pipeline(r)
            or _is_clustering(r)
            or _is_recall(r)
            or _is_dedup_cpu(r)
        )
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


def _short_engine(s: str) -> str:
    """Engine string as emeans-core reports it, without the implementation suffix."""
    if s.startswith("faiss-cpu ") and s.endswith(" NumpyEmeans"):
        return s[: -len(" NumpyEmeans")]
    if s.startswith("faiss.contrib.e_means (faiss ") and s.endswith(")"):
        return "faiss e_means " + s[len("faiss.contrib.e_means (faiss ") : -1]
    return s


def _engine_source(rec: dict) -> str:
    """Distinct engines the repeats of a record ran on, first seen first, or '-' when unknown."""
    seen: list[str] = []
    for rep in rec.get("repeats") or []:
        extras = rep.get("extras") if isinstance(rep, dict) else None
        engine = extras.get("engine") if isinstance(extras, dict) else None
        if engine and isinstance(engine, str):
            short = _short_engine(engine)
            if short not in seen:
                seen.append(short)
    return " / ".join(seen) if seen else "-"


def _row(rec: dict) -> str:
    ok = rec["status"] == "ok"
    iters = str(rec["iterations"]) if ok else "-"
    wall = f"{rec['wall_s_median']:.3f}" if ok else "-"
    inertia = f"{rec['inertia_per_point']:.5f}" if ok else "-"
    source = _engine_source(rec) if ok else "-"
    label = LABELS.get(rec["engine"], rec["engine"])
    return (
        f"| {rec['n']} | {rec['k']} | {label} | {source} | {iters} | {wall} | "
        f"{inertia} | {_status_cell(rec)} |"
    )


def _table(recs: list[dict]) -> list[str]:
    head = [
        (
            "| N | k | Engine | Engine source | Iterations | Wall s (median) | "
            "Inertia per point | Status |"
        ),
        "|---:|---:|---|---|---:|---:|---:|---|",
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


def _on_core(recs: list[dict]) -> bool:
    return bool(recs) and all((r.get("versions") or {}).get("emeans-core") for r in recs)


def render_dedup(recs: list[dict]) -> list[str]:
    """Table of sidecar GPU exact dedup against CPU exact dedup, one row per (d, n)."""
    if _on_core(recs):
        note = (
            "`dedup_exact_gpu_report` and `dedup_exact` are the sidecar's own functions; both run "
            "on emeans-core (GPU and CPU paths). The CPU side ran in a separate CPU-only process "
            "on the same cached data."
        )
    else:
        note = "`dedup_exact_gpu` and `dedup_exact` are the sidecar's own functions."
    out = [
        "### GPU exact dedup against CPU exact dedup",
        "",
        (
            "Clustered unit rows with about 10 % near-duplicates at cosine 0.97 (seeded), "
            "threshold 0.95. Median of 3 runs after an untimed warm-up, one run at n = 200000. "
            + note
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
        gpu_s, speedup = f"{r['gpu_exact_s']:.3f}", _speedup(r.get("speedup"))
        checks = r.get("check_devices")
        if checks is not None and checks != ["gpu"]:
            # A duplicate check redone on the CPU: the time is not a GPU time.
            gpu_s, speedup = f"{gpu_s} (check ran on {'/'.join(checks)})", "-"
        out.append(
            f"| {r['d']} | {r['n']} | {r['cpu_exact_s']:.3f} | {gpu_s} | "
            f"{speedup} | {r['cpu_drops']} / {r['gpu_drops']} | {same} | "
            f"{_gb(r['gpu_peak_allocated_bytes'])} / {_gb(r['gpu_peak_reserved_bytes'])} |"
        )
    return [*out, ""]


def _f3(v) -> str:
    return f"{v:.3f}" if v is not None else "-"


def render_recall(recs: list[dict]) -> list[str]:
    """Hybrid dedup recall per blocking variant, one row per (rows, variant)."""
    out = [
        "### Hybrid dedup recall on the low-contrast corpus",
        "",
        (
            "Low-contrast corpus (a tight cone with near-duplicate pairs placed across cluster "
            "borders), threshold 0.95, cluster size 50, 16 neighbour clusters. Recall is the "
            "share of exact drops that hybrid dedup also finds; agree is the share of blocking "
            "labels equal to an FP32 argmax over the blocking's own centroids. Train s is the "
            "blocking fit, hybrid s the hybrid dedup, exact s the CPU exact dedup."
        ),
        "",
        (
            "| Rows | k | Blocking | Recall | Agree | False drops | Train s | Hybrid s | Exact s "
            "| Peak GB |"
        ),
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def order(r):
        v = r["variant"]
        return (r["n"], RECALL_ORDER.index(v) if v in RECALL_ORDER else 99, v)

    for r in sorted(recs, key=order):
        label = RECALL_LABELS.get(r["variant"], r["variant"])
        out.append(
            f"| {r['n']} | {r.get('k', '-')} | {label} | {r['recall']:.3f} | "
            f"{_f3(r.get('agree'))} | {r.get('false_drops', '-')} | {_f3(r.get('train_s'))} | "
            f"{_f3(r.get('hybrid_dedup_s'))} | {_f3(r.get('exact_cpu_s'))} | "
            f"{_gb(r.get('peak_gpu_bytes'))} |"
        )
    return [*out, ""]


def render_dedup_cpu(recs: list[dict]) -> list[str]:
    """CPU exact dedup, and hybrid dedup where it ran, one row per (d, n)."""
    out = [
        "### CPU exact and hybrid dedup",
        "",
        (
            "Same data as the GPU dedup table, threshold 0.95, the sidecar's CPU functions on "
            "emeans-core. Hybrid s covers the blocking fit (cluster size 50) plus hybrid dedup "
            "with 16 neighbour clusters; hybrid recall is the share of exact drops it also finds."
        ),
        "",
        "| d | n | Exact s | Drops | Hybrid s | Hybrid recall | False drops |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(recs, key=lambda r: (r["d"], r["n"])):
        h = r.get("hybrid")
        hyb = f"{h['s']:.3f} | {h['recall']:.3f} | {h['false_drops']}" if h else "- | - | -"
        out.append(f"| {r['d']} | {r['n']} | {r['cpu_exact_s']:.3f} | {r['cpu_drops']} | {hyb} |")
    return [*out, ""]


def _latest_per_key(recs: list[dict]) -> list[dict]:
    """Clustering cells, the last record per cell key (a resumed run re-runs error cells)."""
    latest: dict[str, dict] = {}
    for r in recs:
        if _is_clustering(r):
            latest[r.get("key") or json.dumps(r, sort_keys=True)] = r
    return list(latest.values())


def _latest(recs: list[dict], key) -> list[dict]:
    """The last record per key, in first-seen key order (the scripts only append, so a re-run
    of a cell adds a record and the newest one wins, as in `_latest_per_key`)."""
    latest: dict = {}
    for r in recs:
        latest[key(r)] = r
    return list(latest.values())


class MixedStacks(ValueError):
    """The recall rows of one table come from different stacks."""


def _rows(recs: list[dict]) -> str:
    return ", ".join(f"n={r['n']} {r['variant']}" for r in recs)


def _redo(recs: list[dict], stage: str) -> str:
    bases = ",".join(str(b) for b in sorted({r.get("base_rows", r["n"]) for r in recs}))
    return (
        f"re-run gpu_recall.py --stage {stage} once for --bases {bases} and score into a fresh "
        "--out, instead of combining records from different runs"
    )


def recall_stack_problem(recs: list[dict]) -> str | None:
    """A message when the recall rows of one table come from different stacks, else None: the
    GPU rows from more than one stack; the CPU baseline rows (core_cpu, cpu_numpy) from more than
    one (emeans-core, faiss-cpu); the CPU baseline's emeans-core not the GPU rows'."""
    gpu = [r for r in recs if "gpu" in r["variant"]]
    cpu = [r for r in recs if "gpu" not in r["variant"]]
    groups: dict[tuple, list[str]] = {}
    for r in gpu:
        groups.setdefault(machine.stack_of(r), []).append(f"n={r['n']} {r['variant']}")
    if len(groups) > 1:
        return (
            "the GPU recall rows mix stacks, one table would compare different software or "
            f"devices: {machine.describe_stacks(groups)}; {_redo(gpu, 'block-gpu')}"
        )
    base: dict[tuple, list[dict]] = {}
    for r in cpu:
        vers = r.get("versions") or {}
        base.setdefault((vers.get("emeans-core"), vers.get("faiss-cpu")), []).append(r)
    if len(base) > 1:
        named = "; ".join(
            f"emeans-core={core} faiss-cpu={faiss} ({_rows(rows)})"
            for (core, faiss), rows in base.items()
        )
        return (
            "the CPU baseline recall rows mix stacks, one table would compare different "
            f"software: {named}; {_redo(cpu, 'cpu')}"
        )
    if cpu and gpu:
        cores: dict = {}
        for r in cpu:
            cores.setdefault((r.get("versions") or {}).get("emeans-core"), []).append(r)
        gcores: dict = {}
        for r in gpu:
            gcores.setdefault((r.get("versions") or {}).get("emeans-core"), []).append(r)
        if set(cores) != set(gcores):
            return (
                "the CPU baseline and the GPU recall rows mix stacks: CPU "
                + ", ".join(f"emeans-core={k} ({_rows(v)})" for k, v in cores.items())
                + "; GPU "
                + ", ".join(f"emeans-core={k} ({_rows(v)})" for k, v in gcores.items())
                + f"; {_redo(cpu + gpu, 'cpu')} and --stage block-gpu"
            )
    return None


def render_sections(recs: list[dict], section: str | None = None) -> str:
    out: list[str] = []
    dedup = _latest([r for r in recs if _is_dedup(r)], lambda r: (r["d"], r["n"]))
    dedup_cpu = _latest([r for r in recs if _is_dedup_cpu(r)], lambda r: (r["d"], r["n"]))
    recall = _latest([r for r in recs if _is_recall(r)], lambda r: (r["n"], r["variant"]))
    problem = recall_stack_problem(recall) if section in (None, "recall") else None
    if problem:
        raise MixedStacks(problem)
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
    if dedup_cpu and section in (None, "dedup", "dedup_cpu"):
        out += render_dedup_cpu(dedup_cpu)
    if recall and section in (None, "recall"):
        out += render_recall(recall)
    if rerank and section in (None, "rerank"):
        out += render_latency(rerank).splitlines() + [""]
    if pipeline and section in (None, "pipeline"):
        out += render_pipeline(pipeline).splitlines() + [""]
    return "\n".join(out).rstrip() + "\n"


def _footer(recs: list[dict], heading: str = "## Run details") -> str:
    """Versions and machines of every record; clustering parameters when clustering cells exist."""
    clustering = _latest_per_key(recs)
    others = [r for r in recs if not _is_clustering(r)]
    every = clustering + others
    gpus: list[str] = []
    for r in clustering:
        for rep in r.get("repeats", []):
            ex = rep.get("extras")
            if isinstance(ex, dict) and ex.get("gpu"):
                desc = f"{ex['gpu']}, HIP {ex.get('hip')}"
                if desc not in gpus:
                    gpus.append(desc)
    versions: dict[str, list[str]] = {}
    machines: list[str] = []
    for r in every:
        v = r.get("versions") or {}
        if v.get("gpu"):
            desc = f"{v['gpu']}, HIP {v.get('hip')}"
            if desc not in gpus:
                gpus.append(desc)
        # Keep every version seen per package, not only the last record's; skip absent packages.
        for pkg, ver in v.items():
            if ver is None or pkg in ("gpu", "hip"):
                continue
            seen = versions.setdefault(pkg, [])
            if str(ver) not in seen:
                seen.append(str(ver))
        m = r.get("machine")
        if m:
            desc = f"{m.get('cpu_model')} ({m.get('cpu_count')} threads), git {m.get('git_sha')}"
            if desc not in machines:
                machines.append(desc)
    if not clustering and not versions and not machines:
        return ""
    lines = [heading, ""]
    if versions:
        joined = ", ".join(f"{k} {' / '.join(v)}" for k, v in sorted(versions.items()))
        lines.append(f"- Versions: {joined}")
    if gpus:
        lines.append(f"- GPU: {'; '.join(gpus)}")
    if machines:
        lines.append(f"- Machine: {'; '.join(machines)}")
    if clustering:

        def every_value(get, fmt=str) -> str:
            # Each distinct value across the cells, so a mixed run is not shown as the first one.
            seen: list[str] = []
            for r in clustering:
                v = get(r)
                if v is not None and fmt(v) not in seen:
                    seen.append(fmt(v))
            return " / ".join(seen) or "-"

        def param(name):
            return every_value(lambda r: (r.get("params") or {}).get(name))

        synthetic = [r for r in clustering if _kind(r) == "latency"]
        gens: list[str] = []
        for r in synthetic:  # the generator describes the synthetic rows only
            g = json.dumps(r.get("generator", {}))
            if g not in gens:
                gens.append(g)
        lines += [
            (
                f"- Seed: {every_value(lambda r: r.get('seed'))}; dimension d = "
                f"{every_value(lambda r: r.get('d'))}"
            ),
            *([f"- Generator: {' / '.join(gens)}"] if gens else []),
            f"- unused_threshold: {param('unused_threshold')}",
            (
                f"- e-means epochs: {param('emeans_epochs')}; Lloyd's iterations: "
                f"{param('lloyd_iters')}"
            ),
            (f"- Wall budget per cell: {every_value(lambda r: r.get('budget_s'), _fmt_budget)} s"),
            "",
            (
                "Inertia per point is `1 - max cosine` to the unit-normalised centroids, measured "
                "by one shared scorer for every engine. Wall time covers training only and "
                "compares different amounts of work per engine; the iteration column shows that."
            ),
        ]
    return "\n".join(lines) + "\n"


def _with_extra(body: str, extra: str | None) -> str:
    if not extra:
        return body
    return body.rstrip() + "\n\n" + extra.strip() + "\n"


def render_page(
    recs: list[dict],
    section: str | None = None,
    *,
    extra: str | None = None,
    v10: list[dict] | None = None,
    v10_extra: str | None = None,
) -> str:
    body = _with_extra(render_sections(recs, section), extra)
    if v10 is None:
        return "# Benchmark results\n\n" + body + "\n" + _footer(recs)
    out = ["# Benchmark results", "", V11_HEADING, "", body.rstrip(), ""]
    foot = _footer(recs, "### Run details")
    if foot:
        out += [foot.rstrip(), ""]
    out += [V10_HEADING, "", V10_INTRO, ""]
    out += [_with_extra(render_sections(v10, section), v10_extra).rstrip(), ""]
    foot = _footer(v10, "### Run details")
    if foot:
        out += [foot.rstrip(), ""]
    return "\n".join(out)


def replace_between_markers(text: str, body: str) -> str | None:
    pat = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pat.search(text):
        return None
    return pat.sub(lambda _m: f"{START}\n{body.rstrip()}\n{END}", text, count=1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="inputs", nargs="+", required=True, help="v1.1 records")
    p.add_argument("--out", default=None)
    p.add_argument("--readme", default=None, help="README to update (v1.1 sections only)")
    p.add_argument(
        "--section",
        # latency: synthetic clustering wall time; rerank: the diversity plugin's rerank latency.
        choices=["latency", "realset", "dedup", "dedup_cpu", "recall", "rerank", "pipeline"],
        default=None,
    )
    p.add_argument("--extra", default=None, help="markdown inserted after the v1.1 tables")
    p.add_argument("--v10-in", dest="v10_in", nargs="+", default=None, help="v1.0 records")
    p.add_argument("--v10-extra", default=None, help="markdown inserted after the v1.0 tables")
    args = p.parse_args(argv)

    try:
        recs = load(args.inputs)
        v10 = load(args.v10_in) if args.v10_in else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for name, group in (("--in", recs), ("--v10-in", v10 or [])):
        bad = unknown_records(group)
        if bad:
            print(
                f"error: {len(bad)} record(s) of unknown kind (first: record {bad[0] + 1} of the "
                f"{name} inputs); this report renders run.py clustering cells, gpu_dedup.py, "
                "gpu_recall.py, latency.py and pipeline_sizes records only",
                file=sys.stderr,
            )
            return 2
    extra = Path(args.extra).read_text() if args.extra else None
    v10_extra = Path(args.v10_extra).read_text() if args.v10_extra else None
    try:
        page = (
            render_page(recs, args.section, extra=extra, v10=v10, v10_extra=v10_extra)
            if args.out
            else None
        )
        body = render_sections(recs, args.section) if args.readme else None
    except MixedStacks as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        Path(args.out).write_text(page)
    if args.readme:
        path = Path(args.readme)
        new = replace_between_markers(path.read_text(), body)
        if new is None:
            print(f"error: {START} / {END} markers not found in {path}", file=sys.stderr)
            return 1
        path.write_text(new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
