import numpy as np
import pytest

from emeans_server.core.cluster import cluster, resolve_k
from emeans_server.core.dedup import TOL, _clip, dedup_exact, dedup_hybrid


def _blocking(x, size=20):
    res = cluster(x, resolve_k(len(x), None, size))
    return res.labels, res.centroids, res.k


def test_probe_covering_all_clusters_equals_exact(clustered):
    x = clustered(800, 32, 40, seed=3, noise=0.3)
    labels, cents, k = _blocking(x)
    kept, dropped = dedup_hybrid(x, 0.9, labels, cents, k - 1, block=64)
    ek, ed = dedup_exact(x, 0.9, block=64)
    assert kept == ek
    assert {j: v[0] for j, v in dropped.items()} == {j: v[0] for j, v in ed.items()}
    assert 0 < len(dropped) < len(x)


@pytest.mark.parametrize("m", [0, 1, 3])
def test_every_drop_is_a_verified_duplicate(clustered, m):
    x = clustered(1200, 32, 60, seed=4, noise=0.3)
    labels, cents, _ = _blocking(x)
    thr = 0.9
    kept, dropped = dedup_hybrid(x, thr, labels, cents, m, block=100)
    kept_set = set(kept)
    assert len(dropped) > 0
    for j, (r, sim) in dropped.items():
        assert r < j and r in kept_set
        dot = float(x[j] @ x[r])
        assert dot >= thr - TOL
        assert sim == pytest.approx(_clip(dot), abs=1e-6)
    assert kept_set.isdisjoint(dropped) and len(kept) + len(dropped) == len(x)


def test_chain_case_keeps_a_different_representative():
    # p=0 deg, e=15 deg, j=30 deg, threshold cos(16 deg): p~e, e~j, p !~ j. Each row has its own
    # cluster and one neighbour is probed. Centroids are placed so e never probes p's cluster
    # (A); j probes e's cluster (B). Exact drops e (as a duplicate of p) and keeps j; hybrid
    # misses e~p, keeps e, then drops j as a duplicate of e. The kept sets differ, not just
    # grow, yet every drop is still a verified duplicate of an earlier kept row.
    deg = np.deg2rad
    x = np.array([[np.cos(deg(a)), np.sin(deg(a)), 0.0] for a in (0, 15, 30)], dtype=np.float32)
    thr = float(np.cos(deg(16)))
    labels = np.array([0, 1, 2], np.int64)
    cents = np.array([[0.0, 0.0, 1.0], [np.cos(deg(15)), np.sin(deg(15)), 0.0], x[2]], np.float32)
    ek, ed = dedup_exact(x, thr)
    hk, hd = dedup_hybrid(x, thr, labels, cents, 1)
    assert (ek, {j: r for j, (r, _) in ed.items()}) == ([0, 2], {1: 0})
    assert (hk, {j: r for j, (r, _) in hd.items()}) == ([0, 1], {2: 1})
    assert not set(hd) <= set(ed)
    for j, (r, _) in hd.items():
        assert r < j and r in hk and float(x[j] @ x[r]) >= thr - TOL


def test_empty():
    x = np.zeros((0, 8), np.float32)
    out = dedup_hybrid(x, 0.9, np.zeros(0, np.int64), np.zeros((1, 8), np.float32), 3)
    assert out == ([], {})
