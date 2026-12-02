"""Diversified top-n selection over unit-norm vectors.

Cluster mode clusters the docs with e-means, takes the most relevant doc of each cluster
and fills the remaining slots by relevance. MMR is maximal marginal relevance, a separate
greedy method that does not use e-means.
"""

from dataclasses import dataclass

import numpy as np

from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD, cluster, resolve_k


@dataclass
class DiversifyResult:
    selected: list[int]
    relevance: list[float]
    method_used: str
    k_used: int | None
    relevance_source: str
    labels: list[int] | None


def relevance(x: np.ndarray, q: np.ndarray, scores: np.ndarray | None) -> tuple[np.ndarray, str]:
    """Provided scores when given, else cosine(query, doc) (rows are unit-norm)."""
    if scores is not None:
        return np.asarray(scores, dtype=np.float64), "provided"
    return (x @ q).astype(np.float64), "cosine"


def _ranked(rel: np.ndarray, idx) -> list[int]:
    return sorted((int(i) for i in idx), key=lambda i: (-rel[i], i))


def select_all(rel: np.ndarray) -> list[int]:
    """Every index sorted by relevance descending, ties to the lowest index."""
    return _ranked(rel, range(len(rel)))


def select_cluster(
    rel: np.ndarray, labels: np.ndarray, top_n: int, fill: str = "relevance"
) -> list[int]:
    """Best doc per non-empty cluster ranked by relevance, then fill the remaining slots.

    fill "relevance" takes the most relevant leftovers. fill "round_robin" takes each
    cluster's second-best, then third-best, and so on, each round ordered by relevance.
    """
    ranked_members = [_ranked(rel, np.flatnonzero(labels == label)) for label in np.unique(labels)]
    leaders = [members[0] for members in ranked_members]
    chosen = _ranked(rel, leaders)[:top_n]
    if len(chosen) < top_n and fill == "round_robin":
        depth = 1
        while len(chosen) < top_n:
            ring = [m[depth] for m in ranked_members if len(m) > depth]
            if not ring:
                break
            chosen += _ranked(rel, ring)[: top_n - len(chosen)]
            depth += 1
    if len(chosen) < top_n:
        taken = set(chosen)
        rest = _ranked(rel, (i for i in range(len(rel)) if i not in taken))
        chosen += rest[: top_n - len(chosen)]
    return chosen


def select_mmr(x: np.ndarray, rel: np.ndarray, top_n: int, lambda_: float) -> list[int]:
    """Greedy maximal marginal relevance: lambda * relevance - (1 - lambda) * redundancy.

    Relevance is min-max rescaled over the candidates and redundancy (max similarity to an
    already selected doc) is rescaled the same way, using the off-diagonal min and max of the
    candidates' similarity matrix, so lambda is relative to the candidate set's spread. This
    keeps the penalty informative when embeddings sit in a tight cone. A constant relevance
    or similarity spread degrades to a flat term instead of dividing by zero.
    """
    n = len(rel)
    lo, hi = float(rel.min()), float(rel.max())
    r = np.ones(n) if hi == lo else (rel - lo) / (hi - lo)
    # One float32 n x n matrix, rescaled in place: no float64 copy, mask or temporaries.
    # The off-diagonal min and max are read by masking the diagonal with +/-inf in turn.
    sim = np.asarray(x @ x.T, dtype=np.float32)
    if n > 1:
        np.fill_diagonal(sim, np.inf)
        s_lo = float(sim.min())
        np.fill_diagonal(sim, -np.inf)
        s_hi = float(sim.max())
        np.fill_diagonal(sim, 1.0)
        if s_hi > s_lo:
            sim -= np.float32(s_lo)
            sim /= np.float32(s_hi - s_lo)
    first = int(np.argmax(r))
    chosen = [first]
    max_sim = sim[:, first].copy()
    taken = np.zeros(n, dtype=bool)
    taken[first] = True
    while len(chosen) < top_n:
        score = lambda_ * r - (1.0 - lambda_) * max_sim
        score[taken] = -np.inf
        nxt = int(np.argmax(score))
        chosen.append(nxt)
        taken[nxt] = True
        max_sim = np.maximum(max_sim, sim[:, nxt])
    return chosen


def diversify(
    x: np.ndarray,
    q: np.ndarray,
    scores: np.ndarray | None,
    top_n: int | None,
    method: str,
    k: int | None,
    lambda_: float,
    seed: int = 1234,
    fill: str = "relevance",
) -> DiversifyResult:
    n = x.shape[0]
    if n == 0:
        _, source = relevance(x, q, scores)
        return DiversifyResult([], [], "none", None, source, None)
    # Work in a canonical row order (lexicographic on the vector components) so that the result
    # does not depend on the order the documents arrive in: a hybrid search merges its vector and
    # keyword results in whichever order they finish, e-means draws its initial centres by row
    # position, and every tie below is broken by position. The selection is mapped back at the end.
    order = np.lexsort(x.T[::-1])
    inverse = np.empty(n, dtype=np.intp)
    inverse[order] = np.arange(n)
    out = _diversify_canonical(
        x[order],
        q,
        None if scores is None else np.asarray(scores)[order],
        top_n,
        method,
        k,
        lambda_,
        seed,
        fill,
    )
    return DiversifyResult(
        [int(order[i]) for i in out.selected],
        out.relevance,
        out.method_used,
        out.k_used,
        out.relevance_source,
        None if out.labels is None else np.asarray(out.labels)[inverse].tolist(),
    )


def _diversify_canonical(
    x: np.ndarray,
    q: np.ndarray,
    scores: np.ndarray | None,
    top_n: int | None,
    method: str,
    k: int | None,
    lambda_: float,
    seed: int,
    fill: str,
) -> DiversifyResult:
    n = x.shape[0]
    rel, source = relevance(x, q, scores)
    if top_n is None or top_n == 0 or top_n >= n:
        sel = select_all(rel)
        return DiversifyResult(sel, [float(rel[i]) for i in sel], "all", None, source, None)
    if method == "mmr":
        sel = select_mmr(x, rel, top_n, lambda_)
        return DiversifyResult(sel, [float(rel[i]) for i in sel], "mmr", None, source, None)
    k_used = resolve_k(n, k if k is not None else top_n, None)
    labels = cluster(x, k_used, seed=seed, unused_threshold=DEFAULT_UNUSED_THRESHOLD).labels
    sel = select_cluster(rel, labels, top_n, fill)
    return DiversifyResult(
        sel, [float(rel[i]) for i in sel], "cluster", k_used, source, labels.tolist()
    )
