"""Scores for the never-fail path: upstream scores when known, else placeholders by rank."""

from __future__ import annotations

PLACEHOLDER_STEP = 1e-4
MAX_FALLBACK_DOCS = 5000


def placeholder_score(rank: int) -> float:
    """Strictly decreasing, in (0, 1], above Dify's default 0.0 threshold for rank < 10000."""
    return 1.0 - rank * PLACEHOLDER_STEP


def fallback_items(
    order: list[int], top_n: int | None, scores: dict[int, float] | None = None
) -> list[tuple[int, float]]:
    order = order[:MAX_FALLBACK_DOCS]
    if isinstance(top_n, int) and not isinstance(top_n, bool) and 0 < top_n < len(order):
        order = order[:top_n]
    if scores is not None and all(i in scores for i in order):
        return [(i, scores[i]) for i in order]
    return [(i, placeholder_score(rank)) for rank, i in enumerate(order)]
