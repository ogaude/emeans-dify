"""Recall harness for hybrid dedup against exact dedup (leader rule, FP32).

Metrics:
  (a) dropped-row recall: |hybrid_dropped & exact_dropped| / |exact_dropped|
  (b) pair recall: of all unordered pairs of rows that share a duplicate group in the exact
      run, the fraction that also share a group in the hybrid run
  (c) precision: every hybrid drop has an earlier kept representative whose FP32 dot product
      with the row is >= threshold - TOL (hybrid may miss a pair, never invents one)

Hybrid drops are NOT a subset of exact drops: when hybrid keeps a row that exact drops, that
extra kept row can then drop a later row that exact keeps (see test_dedup_hybrid's chain
case). So the tests assert the guaranteed property (c), not set inclusion.

The fixture injects near-duplicates at several cosines, plus pairs placed on the border between
two nearby cluster centroids, so a row and its duplicate often carry different blocking labels.
The negative control probes only the own cluster and must fall below the recall gate.
"""

import time
from itertools import combinations

import numpy as np
import pytest

from emeans_server.core.cluster import cluster, resolve_k
from emeans_server.core.dedup import TOL, dedup_exact, dedup_hybrid, groups_from_dropped
from emeans_server.settings import Settings

D = 64
GATE = 0.99


def _unit(v):
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def make_corpus(n_base, d, k_true, seed, noise=1.2):
    rng = np.random.default_rng(seed)
    centers = _unit(rng.normal(size=(k_true, d)))
    lab = rng.integers(0, k_true, size=n_base)
    return _unit(centers[lab] + noise * rng.normal(size=(n_base, d)) / np.sqrt(d))


def _dup_of(rows, target_cos, rng):
    d = rows.shape[1]
    eps = np.sqrt((1.0 / target_cos**2 - 1.0) / d)
    return _unit(rows + eps * rng.normal(size=rows.shape))


def inject_near_dups(x, frac, target_cos, rng):
    n_new = int(len(x) * frac)
    src = rng.choice(len(x), size=n_new, replace=False)
    return np.concatenate([x, _dup_of(x[src], target_cos, rng)])


def inject_border_pairs(x, n_pairs, size, h, rng):
    """Pairs straddling the bisector of two nearby centroids, so the two rows get different
    blocking labels while their cosine stays near 1 - 2*h**2/|mid|**2."""
    res = cluster(x, resolve_k(len(x), None, size))
    c = res.centroids
    g = c @ c.T
    np.fill_diagonal(g, -2)
    nearest = np.argsort(-g, axis=1)[:, :3]
    pairs = [(a, int(b)) for a in range(len(c)) for b in nearest[a] if a < b]
    pick = rng.choice(len(pairs), size=n_pairs, replace=True)
    ca = np.stack([c[pairs[i][0]] for i in pick])
    cb = np.stack([c[pairs[i][1]] for i in pick])
    mid = 0.5 * (ca + cb)
    u = _unit(ca - cb)
    off = rng.normal(size=mid.shape) / np.sqrt(x.shape[1])
    off -= (off * u).sum(1, keepdims=True) * u
    mid = mid + 0.05 * off
    return np.concatenate([x, _unit(mid + h * u), _unit(mid - h * u)])


def build_fixture(seed=0, n_base=4000, border=300):
    rng = np.random.default_rng(seed)
    s = Settings(auth_disabled=True)
    x = make_corpus(n_base, D, 40, seed)
    for frac, cos in ((0.03, 0.90), (0.03, 0.95), (0.03, 0.98), (0.03, 0.99)):
        x = inject_near_dups(x, frac, cos, rng)
    x = inject_border_pairs(x, border, s.dedup_cluster_size, 0.07, rng)
    x = x[rng.permutation(len(x))]
    return x, s


def blocking(x, size):
    res = cluster(x, resolve_k(len(x), None, size))
    return res.labels, res.centroids


def pairs_of(kept, dropped):
    out = set()
    for g in groups_from_dropped(kept, dropped):
        ids = [g["kept_index"]] + [m["index"] for m in g["members"]]
        out.update(combinations(sorted(ids), 2))
    return out


def recall(x, thr, size, m, block=1024):
    labels, cents = blocking(x, size)
    ek, ed = dedup_exact(x, thr, block=block)
    hk, hd = dedup_hybrid(x, thr, labels, cents, m, block=block)
    drop_recall = len(set(hd) & set(ed)) / max(1, len(ed))
    ep, hp = pairs_of(ek, ed), pairs_of(hk, hd)
    pair_recall = len(ep & hp) / max(1, len(ep))
    return drop_recall, pair_recall, (ek, ed, hk, hd, labels)


@pytest.fixture(scope="module")
def fx():
    return build_fixture()


@pytest.mark.parametrize("thr", [0.90, 0.95, 0.98])
def test_recall_gate_and_precision(fx, thr):
    x, s = fx
    dr, pr, (_ek, ed, hk, hd, _) = recall(x, thr, s.dedup_cluster_size, s.dedup_neighbor_clusters)
    print(f"thr={thr} drop_recall={dr:.4f} pair_recall={pr:.4f} exact_drops={len(ed)}")
    assert len(ed) >= 100
    assert dr >= GATE and pr >= GATE
    kept = set(hk)
    for j, (r, _) in hd.items():
        assert r < j and r in kept
        assert float(x[j] @ x[r]) >= thr - TOL


def test_fixture_has_genuine_border_pairs(fx):
    x, s = fx
    _ek, ed = dedup_exact(x, 0.95)
    labels, _ = blocking(x, s.dedup_cluster_size)
    cross_label = sum(1 for j, (r, _) in ed.items() if labels[j] != labels[r])
    print(f"cross_label pairs: {cross_label} of {len(ed)}")
    assert cross_label >= 30


def test_negative_control_own_cluster_only_misses(fx):
    x, s = fx
    dr, _, _ = recall(x, 0.95, s.dedup_cluster_size, 0)
    print(f"negative control (neighbor_clusters=0) drop_recall={dr:.4f}")
    assert dr < GATE


@pytest.mark.slow
def test_recall_table(fx):
    x, _ = fx
    print("\nsize  m  drop_recall pair_recall")
    for size in (20, 50, 100):
        for m in (1, 3, 5, 8):
            dr, pr, _ = recall(x, 0.95, size, m)
            print(f"{size:4d} {m:2d}  {dr:.4f}      {pr:.4f}")


@pytest.mark.slow
def test_timing_50k():
    rng = np.random.default_rng(7)
    x = make_corpus(45000, 384, 200, 7)
    x = inject_near_dups(x, 5000 / 45000, 0.97, rng)
    x = x[rng.permutation(len(x))]
    s = Settings(auth_disabled=True)
    t0 = time.perf_counter()
    _ek, ed = dedup_exact(x, 0.95)
    t1 = time.perf_counter()
    labels, cents = blocking(x, s.dedup_cluster_size)
    t2 = time.perf_counter()
    _hk, hd = dedup_hybrid(x, 0.95, labels, cents, s.dedup_neighbor_clusters)
    t3 = time.perf_counter()
    print(
        f"\n50k d=384: exact {t1 - t0:.1f}s; hybrid {t3 - t1:.1f}s "
        f"(cluster {t2 - t1:.1f}s + dedup {t3 - t2:.1f}s); "
        f"exact_drops={len(ed)} hybrid_drops={len(hd)}"
    )


# ---- low-contrast case -------------------------------------------------------------------
# Mimics real sentence-embedding chunks of one document: every vector sits in a tight cone
# (mean pairwise cosine about 0.87), centroid similarities of any row are nearly tied, and the
# duplicate pairs are borderline (cosine 0.951 to 0.961 against threshold 0.95). Each pair is
# placed, by rejection sampling against the size-50 blocking, so that each row sees the other's
# cluster as its 6th to 8th nearest other cluster. Probing only a few neighbours misses these.

LC_SEEDS = (0, 1, 2)
LC_SIZE = 50
LC_THR = 0.95


def make_low_contrast(seed, n=2000, n_pairs=150, d=384, cone=0.87, size=LC_SIZE, lo=6, hi=8):
    rng = np.random.default_rng(seed)
    mu = np.zeros(d)
    mu[0] = 1.0
    z = np.zeros((n, d))
    z[:, 1:] = rng.normal(size=(n, d - 1))
    x = _unit(np.sqrt(cone) * mu + np.sqrt(1.0 - cone) * _unit(z))
    labels, cents = blocking(x, size)

    pairs = []
    for i in rng.permutation(n):
        if len(pairs) == n_pairs:
            break
        others = np.argsort(-(cents @ x[i]))
        others = others[others != labels[i]]
        for _ in range(60):
            cos = rng.uniform(0.951, 0.961)
            tgt = cents[others[rng.integers(3, 14)]]
            r = rng.normal(size=d) / np.sqrt(d) * 0.5 + tgt
            r -= (r @ x[i]) * x[i]
            r /= np.linalg.norm(r)
            y = _unit((x[i] + np.sqrt(1.0 / cos**2 - 1.0) * r)[None])[0]
            back = np.argsort(-(cents @ y))
            ya = int(back[0])
            if ya == labels[i]:
                continue
            back = back[1:]
            rk_back = int(np.where(back == labels[i])[0][0]) + 1
            rk_fwd = int(np.where(others == ya)[0][0]) + 1
            if lo <= rk_back <= hi and lo <= rk_fwd <= hi:
                pairs.append(y)
                break
    x = np.concatenate([x, np.array(pairs, dtype=np.float32)])
    return x[rng.permutation(len(x))], len(pairs)


@pytest.fixture(scope="module", params=LC_SEEDS)
def low_contrast(request):
    return make_low_contrast(request.param)


@pytest.mark.slow
def test_low_contrast_is_genuinely_low_contrast(low_contrast):
    x, n_pairs = low_contrast
    g = x @ x.T
    mean_cos = float((g.sum() - len(x)) / (len(x) * (len(x) - 1)))
    print(f"\nlow-contrast: n={len(x)} pairs={n_pairs} mean pairwise cosine={mean_cos:.3f}")
    assert 0.85 <= mean_cos <= 0.88
    assert n_pairs >= 100
    _ek, ed = dedup_exact(x, LC_THR)
    sims = [float(x[j] @ x[r]) for j, (r, _) in ed.items()]
    assert len(ed) >= n_pairs
    assert min(sims) >= LC_THR


@pytest.mark.slow
def test_low_contrast_recall(low_contrast):
    x, _ = low_contrast
    s = Settings(auth_disabled=True)
    assert s.dedup_cluster_size == LC_SIZE and s.dedup_neighbor_clusters == 16
    print("\nsize  m  drop_recall pair_recall false_drops")
    for size in (25, 50, 100):
        for m in (1, 3, 5, 8, 10, 16):
            dr, pr, (_ek, _ed, _hk, hd, _) = recall(x, LC_THR, size, m)
            fd = sum(1 for j, (r, _) in hd.items() if float(x[j] @ x[r]) < LC_THR - TOL)
            print(f"{size:4d} {m:2d}  {dr:.4f}      {pr:.4f}      {fd}")
            assert fd == 0

    dr5, _, _ = recall(x, LC_THR, s.dedup_cluster_size, 5)
    assert dr5 < GATE, f"fixture is too easy: neighbours=5 drop recall {dr5:.4f}"

    dr, pr, (_ek, _ed, hk, hd, _) = recall(
        x, LC_THR, s.dedup_cluster_size, s.dedup_neighbor_clusters
    )
    assert dr >= GATE and pr >= GATE
    kept = set(hk)
    for j, (r, _) in hd.items():
        assert r < j and r in kept
        assert float(x[j] @ x[r]) >= LC_THR - TOL
