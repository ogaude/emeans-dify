import emeans_core
import numpy as np

TOL = 1e-6


def dedup_exact(
    x: np.ndarray, threshold: float, block: int = 1024
) -> tuple[list[int], dict[int, tuple[int, float]]]:
    """Leader-rule dedup over unit-norm rows, in index order.

    A row is dropped when its best similarity to an earlier kept row is at least
    ``threshold - TOL``; the representative is that best kept row.
    """
    n, d = x.shape
    if n == 0:
        return [], {}
    block = max(1, int(block))
    cap = max(1, min(n, block * 4))
    kept_idx = np.empty(n, np.int64)
    kept_mat = np.empty((cap, d), np.float32)
    kept_n = 0
    dropped: dict[int, tuple[int, float]] = {}
    cut = threshold - TOL
    for b0 in range(0, n, block):
        blk = x[b0 : b0 + block]
        if kept_n:
            s = blk @ kept_mat[:kept_n].T
            am = s.argmax(1)
            mx = s[np.arange(len(blk)), am]
        else:
            am = np.zeros(len(blk), np.int64)
            mx = np.full(len(blk), -2, np.float32)
        gram = blk @ blk.T
        local: list[int] = []
        for r in range(len(blk)):
            j = b0 + r
            best_sim, best_idx = float(mx[r]), (int(kept_idx[am[r]]) if kept_n else -1)
            if local:
                gs = gram[r, local]
                k = int(gs.argmax())
                if best_idx < 0 or gs[k] > best_sim:
                    best_sim, best_idx = float(gs[k]), b0 + local[k]
            if best_idx >= 0 and best_sim >= cut:
                dropped[j] = (best_idx, _clip(best_sim))
                continue
            local.append(r)
        need = kept_n + len(local)
        if need > len(kept_mat):
            grown = np.empty((min(n, max(need, len(kept_mat) * 2)), d), np.float32)
            grown[:kept_n] = kept_mat[:kept_n]
            kept_mat = grown
        for r in local:
            kept_idx[kept_n] = b0 + r
            kept_mat[kept_n] = blk[r]
            kept_n += 1
    return kept_idx[:kept_n].tolist(), dropped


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
