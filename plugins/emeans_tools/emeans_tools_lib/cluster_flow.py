"""Pure cluster flow: embed unique chunks, ask the sidecar for clusters, reorder or filter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from .batching import EmbedFn, embed_all
from .client import EmeansClient
from .dedup_flow import DEFAULT_MAX_OUTPUT_BYTES, ChunkInput, DedupInputError, _preview, _text_bytes
from .normalize import exact_prepass
from .packing import pack_f32

__all__ = ["ClusterOutcome", "run_cluster"]

BLANK_LABEL = -1


@dataclass
class ClusterOutcome:
    result: list[str] | dict
    labels: list[int]
    cluster_sizes: list[int]
    clusters: dict
    summary: str


def run_cluster(
    inp: ChunkInput,
    *,
    embed_fn: EmbedFn,
    client: EmeansClient,
    cluster_size: int = 10,
    k: int | None = None,
    unused_threshold: float = 0.1,
    mode: Literal["reorder", "representatives"] = "reorder",
    representative: Literal["closest", "top_r"] = "closest",
    r: int = 3,
    max_chunks: int = 2000,
    report_cap_entries: int = 200,
    members_cap: int = 50,
    clusters_cap: int = 200,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> ClusterOutcome:
    general = inp.kind == "general"
    pairs: list[dict] = [] if general else list(inp.pairs or [])
    order_name = "cluster" if mode == "reorder" else "document"

    if general:
        texts = list(inp.general or [])
        noun = "chunks"
        unit = "chunk"
    else:
        if inp.parent_mode == "full_doc":
            clusters = {
                "mode": mode,
                "order": order_name,
                "k_requested": k,
                "target_cluster_size": None if k is not None else cluster_size,
                "unused_threshold": unused_threshold,
                "trained": False,
                "k_used": 1,
                "n_input": len(pairs),
                "n_output": len(pairs),
                "n_blank": 0,
                "clusters": [],
                "clusters_truncated": 0,
                "dropped": [],
                "truncated": 0,
            }
            return ClusterOutcome(
                result={"parent_mode": inp.parent_mode, "parent_child_chunks": pairs},
                labels=[0],
                cluster_sizes=[1],
                clusters=clusters,
                summary="full_doc: only one parent; nothing to cluster",
            )
        texts = [p["parent_content"] for p in pairs]
        noun = "parents"
        unit = "parent"

    n = len(texts)
    if n > max_chunks:
        raise DedupInputError(
            f"Document has {n} chunks, above max_chunks={max_chunks}. "
            "Raise max_chunks (up to 5000) or split the document."
        )

    unique, exact_dups, blanks = exact_prepass(texts)
    blank_set = set(blanks)
    non_blank = [i for i in range(n) if i not in blank_set]
    rep_of = {i: exact_dups.get(i, i) for i in non_blank}

    raw_label: dict[int, int] = {}
    sim_of: dict[int, float] = {}
    k_requested: int | None = k
    target_used: int | None = None if k is not None else cluster_size
    threshold_used: float = unused_threshold
    trained = False
    called_sidecar = False
    if len(unique) >= 2:
        rows = embed_all([texts[i] for i in unique], embed_fn)
        packed = pack_f32(rows)
        resp = (
            client.cluster(packed, k=k, unused_threshold=unused_threshold)
            if k is not None
            else client.cluster(
                packed, target_cluster_size=cluster_size, unused_threshold=unused_threshold
            )
        )
        called_sidecar = True
        trained = bool((resp.get("meta") or {}).get("trained", True))
        k_requested = resp.get("k_requested", k)
        target_used = resp.get("target_cluster_size", target_used)
        # The sidecar echoes the value it used in meta.
        threshold_used = (resp.get("meta") or {}).get("unused_threshold", unused_threshold)
        for pos, i in enumerate(unique):
            raw_label[i] = int(resp["labels"][pos])
            sim_of[i] = float(resp["similarities"][pos])
    else:
        for i in unique:
            raw_label[i] = 0
            sim_of[i] = 1.0

    # Renumber by first appearance in document order; empty sidecar clusters vanish here.
    renumber: dict[int, int] = {}
    label_of: dict[int, int] = {}
    members: list[list[int]] = []
    for i in non_blank:
        raw = raw_label[rep_of[i]]
        if raw not in renumber:
            renumber[raw] = len(renumber)
            members.append([])
        label_of[i] = renumber[raw]
        members[renumber[raw]].append(i)

    def sim(i: int) -> float:
        return sim_of[rep_of[i]]

    ranked = [sorted(m, key=lambda i: (-sim(i), i)) for m in members]
    n_keep = 1 if representative == "closest" else r
    kept_reps = [set(rk[:n_keep]) for rk in ranked]

    if mode == "reorder":
        order = sorted(non_blank, key=lambda i: (label_of[i], i)) + list(blanks)
    else:
        survivors = set(blanks)
        for rs in kept_reps:
            survivors |= rs
        order = [i for i in range(n) if i in survivors]

    out_labels = [label_of.get(i, BLANK_LABEL) for i in order]
    cluster_sizes = [len(m) for m in members]

    entries: list[dict[str, Any]] = []
    for c, m in enumerate(members):
        top = ranked[c][0]
        entry: dict[str, Any] = {
            "label": c,
            "size": len(m),
            "members": m[:members_cap],
            "members_truncated": max(0, len(m) - members_cap),
            "representative_index": top,
            "preview": _preview(texts[top]),
        }
        if representative == "top_r":
            entry["representative_indices"] = sorted(kept_reps[c])
        entries.append(entry)

    dropped: list[dict[str, Any]] = []
    if mode == "representatives":
        for i in non_blank:
            c = label_of[i]
            if i not in kept_reps[c]:
                dropped.append(
                    {
                        "index": i,
                        "cluster": c,
                        "representative_index": ranked[c][0],
                        "preview": _preview(texts[i]),
                    }
                )

    result: list[str] | dict
    if general:
        result = [texts[i] for i in order]
    else:
        result = {
            "parent_mode": inp.parent_mode,
            "parent_child_chunks": [pairs[i] for i in order],
        }

    k_used = len(members)
    clusters_report: dict[str, Any] = {
        "mode": mode,
        "order": order_name,
        "k_requested": k_requested,
        "target_cluster_size": target_used,
        "unused_threshold": threshold_used,
        "trained": trained,
        "k_used": k_used,
        "n_input": n,
        "n_output": len(order),
        "n_blank": len(blanks),
        "clusters": entries[:clusters_cap],
        "clusters_truncated": max(0, len(entries) - clusters_cap),
        "dropped": dropped[:report_cap_entries],
        "truncated": max(0, len(dropped) - report_cap_entries),
    }

    estimate = int(_text_bytes(result) * 1.2) + len(json.dumps(clusters_report).encode("utf-8"))
    if estimate > max_output_bytes:
        raise DedupInputError(
            f"Estimated output size {estimate} bytes is above the limit of {max_output_bytes} "
            "bytes. Split the document into smaller parts."
        )

    if mode == "reorder":
        summary = f"{n} {noun} -> {k_used} clusters (reorder)"
    else:
        summary = (
            f"{n} {noun} -> {k_used} clusters, kept {len(order)} representatives ({representative})"
        )
    if blanks:
        summary += f"; {len(blanks)} blank {noun} kept untouched"
    if called_sidecar and not trained:
        # The sidecar sees distinct texts only (exact duplicates share their original's label).
        summary += f"; k >= distinct {unit} count ({len(unique)}): one per cluster, no clustering"
    return ClusterOutcome(
        result=result,
        labels=out_labels,
        cluster_sizes=cluster_sizes,
        clusters=clusters_report,
        summary=summary,
    )
