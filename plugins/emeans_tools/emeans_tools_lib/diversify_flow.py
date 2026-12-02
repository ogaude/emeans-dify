"""Pure diversify flow: parse retrieval results, embed, call the sidecar, rebuild the result."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .batching import EmbedFn, embed_all
from .client import EmeansClient, SidecarError
from .dedup_flow import DedupInputError, _maybe_json, _preview
from .packing import pack_f32

_RESULT_HINT = "Wire the Knowledge Retrieval `result` output into `retrieval_results`."


class DiversifyInputError(DedupInputError):
    pass


@dataclass
class DiversifyOutcome:
    result: list[dict]
    report: dict
    summary: str


def _text_of(item: dict) -> str:
    for key in ("content", "summary"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _title_of(item: dict) -> str:
    title = item.get("title")
    return _preview(title) if isinstance(title, str) else ""


def _parse_items(items: Any) -> list[dict]:
    try:
        parsed = _maybe_json(items)
    except DedupInputError:
        raise DiversifyInputError(
            f"`retrieval_results` is not valid JSON. {_RESULT_HINT}"
        ) from None
    if parsed is None:
        return []
    if not isinstance(parsed, list) or not all(isinstance(i, dict) for i in parsed):
        raise DiversifyInputError(f"`retrieval_results` must be a list of objects. {_RESULT_HINT}")
    return parsed


def run_diversify(
    items: Any,
    query: str,
    *,
    embed_docs: EmbedFn,
    embed_query: EmbedFn,
    client: EmeansClient,
    rerank_fn: Callable[[str, list[str]], list[tuple[int, float]]] | None = None,
    top_n: int = 5,
    method: str = "cluster",
    k: int | None = None,
    lambda_: float = 0.5,
    max_documents: int = 2000,
    report_cap_entries: int = 200,
) -> DiversifyOutcome:
    parsed = _parse_items(items)
    query = (query or "").strip()
    if not query:
        raise DiversifyInputError("`query` is empty. Bind sys.query or another text variable.")

    usable = [i for i, item in enumerate(parsed) if _text_of(item)]
    usable_set = set(usable)
    unusable = [i for i in range(len(parsed)) if i not in usable_set]
    base_report: dict[str, Any] = {
        "score_source": "cosine",
        "method": method,
        "method_used": "none",
        "k_used": None,
        "top_n": top_n,
        "n_input": len(parsed),
        "n_usable": len(usable),
        "n_unusable": len(unusable),
        "n_selected": 0,
        "selected": [],
        "dropped": [],
        "truncated": 0,
    }

    def dropped_entries(selected: set[int]) -> tuple[list[dict], int]:
        entries = [
            {"index": i, "title": _title_of(parsed[i]), "reason": "no_text"} for i in unusable
        ] + [
            {"index": i, "title": _title_of(parsed[i]), "reason": "not_selected"}
            for i in usable
            if i not in selected
        ]
        return entries[:report_cap_entries], max(0, len(entries) - report_cap_entries)

    if not usable:
        report = {**base_report}
        report["dropped"], report["truncated"] = dropped_entries(set())
        return DiversifyOutcome([], report, _summary(report))
    if len(usable) > max_documents:
        raise DiversifyInputError(
            f"{len(usable)} documents exceed the limit of {max_documents}. "
            "Lower the Knowledge Retrieval top_k."
        )

    texts = [_text_of(parsed[i]) for i in usable]
    query_vec = embed_all([query], embed_query)[0]
    doc_vecs = embed_all(texts, embed_docs)
    scores, source, extra = _relevance_inputs(parsed, usable, texts, query, rerank_fn)
    resp = client.diversify(
        pack_f32([query_vec]),
        pack_f32(doc_vecs),
        scores=scores,
        top_n=None if top_n == 0 else top_n,
        method=method,
        k=k,
        lambda_=lambda_,
    )
    meta = resp.get("meta") or {}
    selected, relevance_out = resp.get("selected"), resp.get("relevance")
    n_docs = len(usable)
    if (
        not isinstance(selected, list)
        or not isinstance(relevance_out, list)
        or len(selected) != len(relevance_out)
        or any(
            isinstance(p, bool) or not isinstance(p, int) or not 0 <= p < n_docs for p in selected
        )
        or len(set(selected)) != len(selected)
    ):
        raise SidecarError("Sidecar error: /diversify returned an invalid selection")
    chosen = sorted(
        zip(resp["selected"], resp["relevance"], strict=True),
        key=lambda p: (-p[1], usable[p[0]]),
    )
    result, selected_report = [], []
    for pos, relevance in chosen:
        idx = usable[pos]
        item = dict(parsed[idx])
        metadata = dict(item["metadata"]) if isinstance(item.get("metadata"), dict) else {}
        previous = metadata.get("score")
        if previous is not None and previous != relevance:
            metadata["original_score"] = previous
        metadata["score"] = relevance
        item["metadata"] = metadata
        result.append(item)
        selected_report.append({"index": idx, "score": relevance, "title": _title_of(item)})

    report = {
        **base_report,
        **extra,
        "score_source": source,
        "method_used": meta.get("method_used", method),
        "k_used": meta.get("k_used"),
        "n_selected": len(result),
        "selected": selected_report,
    }
    report["dropped"], report["truncated"] = dropped_entries({e["index"] for e in selected_report})
    return DiversifyOutcome(result, report, _summary(report))


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _relevance_inputs(
    parsed: list[dict],
    usable: list[int],
    texts: list[str],
    query: str,
    rerank_fn: Callable[[str, list[str]], list[tuple[int, float]]] | None,
) -> tuple[list[float] | None, str, dict]:
    """Pick the relevance the sidecar uses: rerank scores, retrieval scores, else cosine."""
    if rerank_fn is not None:
        returned = {i: float(sc) for i, sc in rerank_fn(query, texts) if 0 <= i < len(texts)}
        if not returned:
            raise DiversifyInputError("rerank model returned no documents")
        floor = min(returned.values()) - 1.0
        scores = [returned.get(i, floor) for i in range(len(texts))]
        return scores, "rerank", {"rerank_missing": len(texts) - len(returned)}
    present = [_metadata_score(parsed[i]) for i in usable]
    have = [sc for sc in present if sc is not None]
    if len(have) == len(present):
        return [float(sc) for sc in have], "retrieval", {}
    extra = {"partial_scores": True} if have else {}
    return None, "cosine", extra


def _metadata_score(item: dict) -> float | None:
    metadata = item.get("metadata")
    score = metadata.get("score") if isinstance(metadata, dict) else None
    return score if _is_number(score) else None


def _summary(report: dict) -> str:
    return (
        f"selected {report['n_selected']} of {report['n_input']} documents "
        f"({report['method_used']}, score: {report['score_source']})"
    )
