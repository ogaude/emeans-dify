import emeans_core
import numpy as np

TOL = 1e-6


def dedup_exact(
    x: np.ndarray, threshold: float, block: int = 1024
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """Leader-rule dedup over unit-norm rows, in index order, comparing every pair.

    A row is dropped when its best similarity to an earlier kept row is at least
    ``threshold - TOL``; the representative is that best kept row (the earliest one on equal
    similarities). Similarities that close to the cut are computed again in float64, so at
    threshold 1.0 every exact copy drops. Runs on the CPU through emeans-core.
    """
    n, _ = x.shape
    if n == 0:
        return [], {}
    report = emeans_core.dedup(
        x,
        threshold=threshold,
        exact=True,
        device="cpu",
        tie_break="index",
        block_size=max(1, int(block)),
    )
    return _kept_dropped(report)


def dedup_hybrid(
    x: np.ndarray,
    threshold: float,
    labels: np.ndarray,
    centroids: np.ndarray,
    neighbor_clusters: int,
    block: int = 1024,
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """Leader-rule dedup that compares each row only with kept rows in nearby clusters.

    Each row is compared with earlier kept rows in its own cluster (``labels``) and in the
    ``neighbor_clusters`` other clusters whose centroids (divided by their norms) are most similar
    to that row. A row drops when its best similarity to an earlier kept row is at least
    ``threshold - TOL``; similarities that close to the cut are computed again in float64. Only
    earlier kept rows can drop a row, so this never drops a row that is not a duplicate. It can
    miss a drop and keep a near-duplicate that exact would drop; that extra kept row may then drop
    a later row that exact keeps, so the kept set can differ from exact (a different
    representative), not only grow. Runs on the CPU through emeans-core.
    """
    n, _ = x.shape
    if n == 0:
        return [], {}
    report = emeans_core.dedup(
        x,
        threshold=threshold,
        blocking=(labels, centroids),
        neighbor_clusters=max(0, int(neighbor_clusters)),
        block_size=max(1, int(block)),
        device="cpu",
        tie_break="index",
    )
    return _kept_dropped(report)


def _kept_dropped(report) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """Kept rows and {dropped row: (representative, similarity)} from an emeans-core report."""
    dropped = {int(d.index): (int(d.kept_index), _clip(d.score)) for d in report.drops}
    return [int(i) for i in report.kept], dropped


def _clip(v) -> float:
    return float(min(1.0, max(-1.0, float(v))))


def groups_from_dropped(kept: list[int], dropped: dict[int, tuple[int, float]]) -> list[dict]:
    parent: dict[int, int] = {}

    def find(a: int) -> int:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for j, (k, _) in dropped.items():
        rj, rk = find(j), find(k)
        if rj != rk:
            # keep the smaller index as root so the root is the kept representative
            lo, hi = (rj, rk) if rj < rk else (rk, rj)
            parent[hi] = lo
    members: dict[int, list[dict]] = {}
    for j in sorted(dropped):
        members.setdefault(find(j), []).append({"index": j, "similarity": dropped[j][1]})
    return [{"kept_index": root, "members": members[root]} for root in sorted(members)]
