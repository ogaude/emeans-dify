"""Rerank flow: optional upstream rerank, embeddings, cosine relevance, sidecar diversify."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Protocol

from .config import DiversityConfig
from .log import get_logger
from .packing import pack_f32

_now = time.monotonic
MAX_DEADLINE_S = 90.0


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Sidecar(Protocol):
    def diversify(self, query, vectors, **kwargs) -> dict: ...


class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]: ...


class DeadlineExceeded(Exception):
    def __init__(self, step: str):
        super().__init__(f"deadline exceeded before {step}")
        self.step = step


class Deadline:
    """Overall time budget across every HTTP call of one rerank request."""

    def __init__(self, total_s: float):
        self._end = _now() + total_s

    @classmethod
    def for_timeout(cls, call_timeout: float) -> Deadline:
        return cls(min(6 * call_timeout, MAX_DEADLINE_S))

    def remaining(self) -> float:
        return self._end - _now()

    def check(self, step: str) -> None:
        if self.remaining() <= 0:
            raise DeadlineExceeded(step)

    def call_timeout(self, step: str, per_call: float) -> float:
        """Timeout for the next HTTP call: the per-call limit capped by the time left."""
        self.check(step)
        return max(0.05, min(per_call, self.remaining()))


class FlowFallback(Exception):
    """The flow cannot finish; carries what the upstream reranker produced, if it ran."""

    def __init__(
        self,
        step: str,
        error: str,
        upstream_order: list[int] | None = None,
        upstream_scores: dict[int, float] | None = None,
    ):
        super().__init__(f"{step} failed: {error}")
        self.step = step
        self.error = error
        self.upstream_order = upstream_order
        self.upstream_scores = upstream_scores


@dataclass
class RerankOutcome:
    items: list[tuple[int, float]]
    mode: str  # "empty" | "all" | "diversified" | "fallback"
    relevance_source: str = "cosine"  # "cosine" | "upstream" | "placeholder"
    note: str = ""
    candidates: int = 0
    dropped: list[tuple[int, float]] = field(default_factory=list)


def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _run_upstream(
    reranker: Reranker, query: str, docs: list[str], live: list[int]
) -> tuple[list[int], dict[int, float]]:
    """Score every non-blank doc; return (order by score, scores by doc index)."""
    pairs = reranker.rerank(query, [docs[i] for i in live])
    scores: dict[int, float] = {}
    for pos, score in pairs:
        if not (isinstance(pos, int) and 0 <= pos < len(live)) or live[pos] in scores:
            raise ValueError("upstream returned invalid indices")
        scores[live[pos]] = score
    if len(scores) != len(live):
        raise ValueError("upstream did not score every document")
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return order, scores


def _finish(
    items: list[tuple[int, float]], top_n: int | None, score_threshold: float | None
) -> list[tuple[int, float]]:
    """Apply the threshold and top_n contract to a non-diversified, non-fallback result.

    Dify's runner filters and truncates again, but the model output must honour the request on
    its own, the same way the diversified branch does.
    """
    if score_threshold is not None:
        items = [(i, s) for i, s in items if s >= score_threshold]
    if isinstance(top_n, int) and not isinstance(top_n, bool) and top_n > 0:
        items = items[:top_n]
    return items


def run_rerank(
    cfg: DiversityConfig,
    query: str,
    docs: list[str],
    top_n: int | None,
    score_threshold: float | None,
    *,
    embedder: Embedder,
    sidecar: Sidecar,
    reranker: Reranker | None = None,
    deadline: Deadline | None = None,
) -> RerankOutcome:
    log = get_logger()
    n = len(docs)
    if n == 0:
        return RerankOutcome([], "empty")
    if not query.strip():
        raise FlowFallback("query", "BlankQuery")

    live = [i for i in range(n) if docs[i].strip()]
    up_order: list[int] | None = None
    up_scores: dict[int, float] | None = None
    if reranker is not None and live:
        try:
            if deadline is not None:
                deadline.check("upstream rerank")
            up_order, up_scores = _run_upstream(reranker, query, docs, live)
        except Exception as exc:  # noqa: BLE001 - any failure degrades to the fallback
            log.warning(
                "upstream rerank failed (%s); continuing with cosine relevance",
                type(exc).__name__,
            )
            up_order = up_scores = None
    upstream_ok = up_scores is not None
    source = "upstream" if upstream_ok else "cosine"

    def fail(step: str, exc: Exception) -> FlowFallback:
        return FlowFallback(step, type(exc).__name__, up_order, up_scores)

    live_set = set(live)
    window = range(min(n, cfg.max_candidates))
    if upstream_ok:
        assert up_order is not None
        candidates = up_order[: cfg.max_candidates]
        blank_tail = [i for i in range(n) if i not in live_set]
    else:
        candidates = [i for i in window if i in live_set]
        blank_tail = [i for i in window if i not in live_set]
    if not candidates:
        return RerankOutcome(
            _finish([(i, 0.0) for i in blank_tail], top_n, score_threshold), "all", source
        )

    def embed(step: str, texts: list[str]) -> list[list[float]]:
        try:
            if deadline is not None:
                deadline.check(step)
            vectors = embedder.embed(texts)
            if len(vectors) != len(texts):
                raise ValueError("embedding count does not match the number of inputs")
            return vectors
        except Exception as exc:  # noqa: BLE001 - any failure degrades to the fallback
            raise fail("embedding", exc) from None

    qvec: list[float] | None = None
    doc_vecs: list[list[float]] | None = None
    if upstream_ok:
        assert up_scores is not None
        relevance = [up_scores[i] for i in candidates]
    else:
        vectors = embed(
            "embedding", [cfg.query_prefix + query] + [cfg.doc_prefix + docs[i] for i in candidates]
        )
        qvec, doc_vecs = vectors[0], vectors[1:]
        relevance = [cosine(qvec, v) for v in doc_vecs]

    want_all = top_n is None or top_n <= 0 or top_n >= n or top_n >= len(candidates)
    if want_all:
        order = sorted(range(len(candidates)), key=lambda j: (-relevance[j], candidates[j]))
        items = [(candidates[j], relevance[j]) for j in order]
        items += [(i, 0.0) for i in blank_tail]
        return RerankOutcome(
            _finish(items, top_n, score_threshold), "all", source, candidates=len(candidates)
        )

    assert top_n is not None
    keep = [
        j
        for j in range(len(candidates))
        if score_threshold is None or relevance[j] >= score_threshold
    ]
    if not keep:
        return RerankOutcome([], "empty", source, candidates=len(candidates))
    if len(keep) <= top_n:
        keep.sort(key=lambda j: (-relevance[j], candidates[j]))
        return RerankOutcome(
            _finish([(candidates[j], relevance[j]) for j in keep], top_n, score_threshold),
            "all",
            source,
            candidates=len(candidates),
        )

    if doc_vecs is None:
        vectors = embed(
            "embedding",
            [cfg.query_prefix + query] + [cfg.doc_prefix + docs[candidates[j]] for j in keep],
        )
        qvec, doc_vecs = vectors[0], vectors[1:]
    else:
        doc_vecs = [doc_vecs[j] for j in keep]
    assert qvec is not None
    kept_rel = [relevance[j] for j in keep]

    k = None if cfg.cluster_count is None else min(cfg.cluster_count, len(keep))
    try:
        if deadline is not None:
            deadline.check("sidecar")
        response = sidecar.diversify(
            pack_f32([qvec]),
            pack_f32(doc_vecs),
            scores=kept_rel,
            top_n=top_n,
            method=cfg.method,
            k=k,
            lambda_=cfg.lambda_,
            fill=cfg.fill if cfg.method == "cluster" else "relevance",
        )
        selected = response.get("selected") if isinstance(response, dict) else None
        if not isinstance(selected, list) or not all(
            isinstance(p, int) and not isinstance(p, bool) and 0 <= p < len(keep) for p in selected
        ):
            raise ValueError("sidecar returned an invalid selection")
        if len(set(selected)) != len(selected):
            raise ValueError("sidecar returned duplicate indices")
    except Exception as exc:  # noqa: BLE001 - any failure degrades to the fallback
        raise fail("sidecar", exc) from None
    chosen = set(selected)
    picked = {keep[p] for p in chosen}
    dropped = [(candidates[j], relevance[j]) for j in range(len(candidates)) if j not in picked]
    return RerankOutcome(
        [(candidates[keep[p]], kept_rel[p]) for p in selected],
        "diversified",
        source,
        candidates=len(candidates),
        dropped=dropped,
    )
