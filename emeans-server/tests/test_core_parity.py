"""Parity of the sidecar's CPU clustering, hybrid and exact dedup with the v1.0 code (tests/reference_v10.py).

The v1.0 functions are the references; the sidecar's own functions must give the same results:
cluster labels, sizes and centroids equal, similarities within 1e-6; dedup kept rows and
representatives equal, similarities within 2e-6.

Dedup equality is only a fair demand where FP32 rounding cannot decide a pair, so each dedup case
first passes a guard computed in float64 (05-CONTEXT D-10a):
  a1  every compared pair is more than 1e-4 from ``threshold - TOL``;
  a2  where a row's last probed and first unprobed clusters are within 1e-5, no earlier kept row of
      either cluster comes within 1e-4 of the cut (the swap cannot change the row's outcome);
  a3  every dropped row's best candidate leads the second by more than 1e-5.
"""

import subprocess
import sys
import textwrap
from functools import cache
from pathlib import Path

import emeans_core
import numpy as np
import pytest
import reference_v10 as ref
from conftest import b64
from fastapi.testclient import TestClient
from test_dedup_recall import inject_near_dups, make_corpus

from emeans_server.app import create_app
from emeans_server.core import cluster as cluster_mod
from emeans_server.core import dedup as dedup_mod
from emeans_server.core.cluster import resolve_k
from emeans_server.core.dedup import TOL
from emeans_server.settings import Settings
from emeans_server.wire import VectorsIn, decode_vectors

AUTH = {"Authorization": "Bearer test-key"}
CLUSTER_SIM_TOL = 1e-6
DEDUP_SIM_TOL = 2e-6
PAIR_MARGIN = 1e-4
PROBE_GAP = 1e-5
TOP2_GAP = 1e-5


def unit(v):
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


@cache
def corpus(d: int, seed: int = 2) -> np.ndarray:
    """About 2,000 rows in 40 topics, with near-duplicates injected at cosines 0.97 and 0.99.

    Seed 2 because seeds 0 and 1 put one 64-d pair 8.9e-5 and 9.2e-5 from the 0.98 cut, inside
    the guard's margin (a1); every case passes the guard with seed 2.
    """
    rng = np.random.default_rng(seed)
    x = make_corpus(1780, d, 40, seed)
    x = inject_near_dups(x, 0.06, 0.97, rng)
    x = inject_near_dups(x, 0.06, 0.99, rng)
    return np.ascontiguousarray(x[rng.permutation(len(x))])


@cache
def ties(d: int, seed: int = 3) -> np.ndarray:
    """Every row of a 500-row corpus repeated 4 times, in random order (exact ties)."""
    base = make_corpus(500, d, 40, seed)
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(np.repeat(base, 4, axis=0)[rng.permutation(2000)])


@cache
def blocking(name: str, d: int):
    x = corpus(d) if name == "corpus" else ties(d)
    res = ref.cluster(x, resolve_k(len(x), None, 50))
    return res.labels, res.centroids


def data(name: str, d: int) -> np.ndarray:
    return corpus(d) if name == "corpus" else ties(d)


# ---------- guard (D-10a) ----------


def _norm64(a):
    a = np.asarray(a, dtype=np.float64)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, n, out=np.zeros_like(a), where=n > 0)


def guard(x, threshold, labels, centroids, m, kept, dropped) -> dict:
    """Float64 margins of one dedup case; see the module docstring."""
    x64, c64 = _norm64(x), _norm64(centroids)
    n, k = len(x64), len(c64)
    sims = x64 @ x64.T
    cut = threshold - TOL
    kept_mask = np.zeros(n, bool)
    kept_mask[kept] = True
    sc = x64 @ c64.T
    sc[np.arange(n), labels] = np.inf
    order = np.argsort(-sc, axis=1, kind="stable")
    probes = min(m + 1, k)
    check_gap = 0 < m and m + 1 < k
    pair, gap_hit, top2 = np.inf, np.inf, np.inf
    min_gap = np.inf
    for j in range(n):
        earlier_kept = np.flatnonzero(kept_mask[:j])
        probed = order[j, :probes]
        cand = earlier_kept[np.isin(labels[earlier_kept], probed)]
        if cand.size:
            s = sims[j, cand]
            pair = min(pair, float(np.abs(s - cut).min()))
            if j in dropped and cand.size > 1:
                t = np.sort(s)
                top2 = min(top2, float(t[-1] - t[-2]))
        if check_gap:
            g = float(sc[j, order[j, m]] - sc[j, order[j, m + 1]])
            min_gap = min(min_gap, g)
            if g < PROBE_GAP:
                swap = earlier_kept[np.isin(labels[earlier_kept], order[j, m : m + 2])]
                if swap.size:
                    gap_hit = min(gap_hit, float(cut - sims[j, swap].max()))
    return {"pair": pair, "swap": gap_hit, "top2": top2, "min_gap": min_gap}


def assert_guard(g: dict) -> None:
    assert g["pair"] > PAIR_MARGIN, f"a1: a compared pair is {g['pair']:.1e} from the cut"
    assert g["swap"] > PAIR_MARGIN, f"a2: a probe near-tie can change a row: {g}"
    assert g["top2"] > TOP2_GAP, f"a3: two candidates are {g['top2']:.1e} apart"


# ---------- function level ----------


def assert_same_cluster(a, b):
    assert a.k == b.k and a.trained == b.trained
    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.sizes, b.sizes)
    assert np.array_equal(a.centroids, b.centroids)
    assert np.abs(a.similarities - b.similarities).max() <= CLUSTER_SIM_TOL


CLUSTER_KW = [
    {},
    {"seed": 7},
    {"nepochs": 12},
    {"unused_threshold": 0.0},
    {"unused_threshold": 0.4},
]


@pytest.mark.parametrize("d", [64, 384])
@pytest.mark.parametrize("kw", CLUSTER_KW, ids=lambda kw: str(kw) or "defaults")
def test_cluster_parity(d, kw):
    x = corpus(d)
    k = resolve_k(len(x), None, 50)
    assert_same_cluster(cluster_mod.cluster(x, k, **kw), ref.cluster(x, k, **kw))


@pytest.mark.parametrize("d", [64, 384])
@pytest.mark.parametrize("k", ["one", "n"])
def test_cluster_parity_edge_k(d, k):
    x = corpus(d)
    kk = 1 if k == "one" else len(x)
    assert_same_cluster(cluster_mod.cluster(x, kk), ref.cluster(x, kk))


@pytest.mark.parametrize("kw", CLUSTER_KW + [{"k": 1}, {"k": 200}], ids=str)
def test_cluster_parity_small_768(kw):
    x = unit(np.random.default_rng(3).normal(size=(200, 768)))
    kw = dict(kw)
    k = kw.pop("k", 4)
    assert_same_cluster(cluster_mod.cluster(x, k, **kw), ref.cluster(x, k, **kw))


def assert_same_dedup(a, b):
    (ka, da), (kb, db) = a, b
    assert ka == kb, "kept rows differ"
    assert da.keys() == db.keys(), "dropped rows differ"
    assert all(da[j][0] == db[j][0] for j in da), "representatives differ"
    for j in da:
        assert abs(da[j][1] - db[j][1]) <= DEDUP_SIM_TOL
        assert -1.0 <= da[j][1] <= 1.0


@cache
def guarded(name, d, threshold, m):
    x = data(name, d)
    labels, centroids = blocking(name, d)
    kept, dropped = ref.dedup_hybrid(x, threshold, labels, centroids, m)
    return guard(x, threshold, labels, centroids, m, kept, dropped)


@pytest.mark.parametrize("name", ["corpus", "ties"])
@pytest.mark.parametrize("d", [64, 384])
@pytest.mark.parametrize("threshold", [0.90, 0.95, 0.98])
@pytest.mark.parametrize("m", [0, 2, 16, "k-1"])
@pytest.mark.parametrize("block", [100, 1024])
def test_dedup_hybrid_parity(name, d, threshold, m, block):
    x = data(name, d)
    labels, centroids = blocking(name, d)
    m = len(centroids) - 1 if m == "k-1" else m
    assert_guard(guarded(name, d, threshold, m))
    got = dedup_mod.dedup_hybrid(x, threshold, labels, centroids, m, block=block)
    want = ref.dedup_hybrid(x, threshold, labels, centroids, m, block=block)
    assert_same_dedup(got, want)


def one_cluster(x):
    """Blocking that makes every earlier kept row a candidate: what exact dedup compares.

    One cluster (all labels 0) whose centroid is the normalised mean row, with m=0. The guard's
    a2 then has nothing to check; a1 and a3 apply.
    """
    mean = np.asarray(x, dtype=np.float64).mean(axis=0, keepdims=True)
    return np.zeros(len(x), np.int64), (mean / np.linalg.norm(mean)).astype(np.float32)


@cache
def guarded_exact(name, d, threshold, block):
    x = data(name, d)
    kept, dropped = ref.dedup_exact(x, threshold, block=block)
    labels, centroids = one_cluster(x)
    return guard(x, threshold, labels, centroids, 0, kept, dropped)


@pytest.mark.parametrize("name", ["corpus", "ties"])
@pytest.mark.parametrize("d", [64, 384])
@pytest.mark.parametrize("threshold", [0.90, 0.95, 0.98])
@pytest.mark.parametrize("block", [100, 1024])
def test_dedup_exact_parity(name, d, threshold, block):
    x = data(name, d)
    assert_guard(guarded_exact(name, d, threshold, block))
    got = dedup_mod.dedup_exact(x, threshold, block=block)
    want = ref.dedup_exact(x, threshold, block=block)
    assert_same_dedup(got, want)


def test_dedup_exact_parity_empty():
    x = np.zeros((0, 8), np.float32)
    assert dedup_mod.dedup_exact(x, 0.9) == ref.dedup_exact(x, 0.9) == ([], {})


def test_dedup_hybrid_parity_empty():
    x = np.zeros((0, 8), np.float32)
    c = np.zeros((1, 8), np.float32)
    lab = np.zeros(0, np.int64)
    assert dedup_mod.dedup_hybrid(x, 0.9, lab, c, 2) == ref.dedup_hybrid(x, 0.9, lab, c, 2)


# ---------- threshold = 1.0 (D-11): exempt from the guard ----------


def exact_copy_sets():
    rng = np.random.default_rng(5)
    out = []
    for d in (384, 768):
        base = make_corpus(250, d, 20, d)
        out.append((f"corpus d={d}", base))
        signs = rng.choice([-1.0, 1.0], size=(250, d)) / np.sqrt(d)
        out.append((f"signs d={d}", signs.astype(np.float32)))
    sets = []
    for name, base in out:
        x = np.ascontiguousarray(np.repeat(base, 4, axis=0)[rng.permutation(1000)])
        sets.append((name, x))
    return sets


def test_threshold_one_exact_copies_v10_counts():
    """Records how many exact copies v1.0 keeps at threshold 1.0 (no assertion on that count)."""
    for name, x in exact_copy_sets():
        labels, centroids = blocking_for(x)
        kh, _ = ref.dedup_hybrid(x, 1.0, labels, centroids, 16)
        ke, _ = ref.dedup_exact(x, 1.0)
        print(
            f"threshold=1.0 {name}: 250 distinct rows; v1.0 hybrid keeps {len(kh)}, exact keeps {len(ke)}"
        )
        assert len(kh) >= 250 and len(ke) >= 250


def blocking_for(x):
    res = ref.cluster(x, resolve_k(len(x), None, 50))
    return res.labels, res.centroids


def test_threshold_one_drops_every_exact_copy():
    """D-11: on emeans-core, hybrid dedup at threshold 1.0 drops every exact copy."""
    for name, x in exact_copy_sets():
        labels, centroids = blocking_for(x)
        kept, dropped = dedup_mod.dedup_hybrid(x, 1.0, labels, centroids, 16)
        assert len(kept) == 250, name
        first = {}
        for i, row in enumerate(x):
            first.setdefault(row.tobytes(), i)
        assert sorted(first.values()) == kept, name
        for j, (rep, sim) in dropped.items():
            assert rep == first[x[j].tobytes()], name
            assert abs(sim - 1.0) <= DEDUP_SIM_TOL, (name, sim)


def test_threshold_one_exact_drops_every_exact_copy():
    """Exact dedup on emeans-core at threshold 1.0 drops every exact copy (owner: switch-both)."""
    for name, x in exact_copy_sets():
        kept, dropped = dedup_mod.dedup_exact(x, 1.0)
        assert len(kept) == 250, name
        first = {}
        for i, row in enumerate(x):
            first.setdefault(row.tobytes(), i)
        assert sorted(first.values()) == kept, name
        for j, (rep, sim) in dropped.items():
            assert rep == first[x[j].tobytes()], name
            assert abs(sim - 1.0) <= DEDUP_SIM_TOL, (name, sim)


@pytest.mark.parametrize("d", [64, 384])
def test_dedup_hybrid_uneven_centroids(d):
    """Core ranks clusters against centroids divided by their norms: same as v1.0 given those."""
    x = corpus(d)
    labels, centroids = blocking("corpus", d)
    scale = np.random.default_rng(9).uniform(0.5, 2.0, size=(len(centroids), 1))
    uneven = (centroids * scale).astype(np.float32)
    norms = np.linalg.norm(uneven, axis=1, keepdims=True)
    unit_c = (uneven / norms).astype(np.float32)
    kept, dropped = ref.dedup_hybrid(x, 0.95, labels, unit_c, 2)
    assert_guard(guard(x, 0.95, labels, unit_c, 2, kept, dropped))
    got = dedup_mod.dedup_hybrid(x, 0.95, labels, uneven, 2)
    assert_same_dedup(got, (kept, dropped))


def test_core_called_with_planned_arguments(monkeypatch):
    """D-03 and D-04: the keyword values passed to emeans-core."""
    calls = {}

    def record(name, fn):
        def wrapper(*args, **kw):
            calls[name] = kw
            return fn(*args, **kw)

        return wrapper

    monkeypatch.setattr(emeans_core, "fit", record("fit", emeans_core.fit))
    monkeypatch.setattr(emeans_core, "dedup", record("dedup", emeans_core.dedup))
    x = corpus(64)
    res = cluster_mod.cluster(x, 40, seed=7, nepochs=12, unused_threshold=0.4)
    assert calls["fit"] == {
        "spherical": True,
        "device": "cpu",
        "init": "sample",
        "nepochs": 12,
        "seed": 7,
        "unused_threshold": 0.4,
    }
    dedup_mod.dedup_hybrid(x, 0.95, res.labels, res.centroids, -3, block=0)
    kw = calls["dedup"]
    assert kw.pop("blocking")[0] is res.labels
    assert kw == {
        "threshold": 0.95,
        "neighbor_clusters": 0,
        "block_size": 1,
        "device": "cpu",
        "tie_break": "index",
    }
    monkeypatch.setattr(emeans_core, "dedup", record("dedup_exact", emeans_core.dedup))
    dedup_mod.dedup_exact(x, 0.95, block=0)
    assert calls["dedup_exact"] == {
        "threshold": 0.95,
        "exact": True,
        "device": "cpu",
        "tie_break": "index",
        "block_size": 1,
    }


def test_core_paths_import_no_gpu_stack():
    code = textwrap.dedent(
        """
        import sys
        import numpy as np
        from emeans_server.core.cluster import cluster
        from emeans_server.core.dedup import dedup_hybrid
        rng = np.random.default_rng(0)
        x = rng.normal(size=(600, 32)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        res = cluster(x, 12)
        dedup_hybrid(x, 0.9, res.labels, res.centroids, 2)
        bad = [m for m in ("torch", "emeans_rocm") if m in sys.modules]
        assert not bad, bad
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------- HTTP level ----------


def client() -> TestClient:
    return TestClient(create_app(Settings(api_key="test-key")))


def use_references(monkeypatch):
    monkeypatch.setattr("emeans_server.api.cluster.cluster", ref.cluster)
    monkeypatch.setattr("emeans_server.api.dedup.cluster", ref.cluster)
    monkeypatch.setattr("emeans_server.api.dedup.dedup_hybrid", ref.dedup_hybrid)
    monkeypatch.setattr("emeans_server.api.dedup.dedup_exact", ref.dedup_exact)
    monkeypatch.setattr("emeans_server.core.diversify.cluster", ref.cluster)


def both(monkeypatch, path, body):
    new = client().post(path, json=body, headers=AUTH)
    with monkeypatch.context() as mp:
        use_references(mp)
        old = client().post(path, json=body, headers=AUTH)
    assert new.status_code == 200, new.text
    assert old.status_code == 200, old.text
    return new.json(), old.json()


def assert_same_json(a, b, tol, path="$"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for key in a:
            # meta.engine is emeans-core's own label now; the v1.0 reference leaves it unset.
            if key != "timings_ms" and f"{path}.{key}" != "$.meta.engine":
                assert_same_json(a[key], b[key], tol, f"{path}.{key}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            assert_same_json(u, v, tol, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert abs(a - b) <= tol, f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_http_cluster_parity(monkeypatch):
    x = corpus(64)
    new, old = both(monkeypatch, "/cluster", {"vectors": b64(x), "k": 40, "seed": 7})
    assert_same_json(new, old, CLUSTER_SIM_TOL)


def test_http_cluster_k_equals_n_parity(monkeypatch):
    x = unit(np.random.default_rng(4).normal(size=(200, 64)))
    new, old = both(monkeypatch, "/cluster", {"vectors": b64(x), "k": 200})
    assert new["meta"]["trained"] is False
    assert_same_json(new, old, CLUSTER_SIM_TOL)


def test_http_dedup_hybrid_parity(monkeypatch):
    x, threshold = corpus(384), 0.95
    new, old = both(
        monkeypatch, "/dedup", {"vectors": b64(x), "threshold": threshold, "method": "hybrid"}
    )
    assert new["meta"]["method"] == "hybrid"
    s = Settings(api_key="test-key")
    xd = decode_vectors(VectorsIn(**b64(x)), s)
    res = cluster_mod.cluster(xd, resolve_k(len(xd), None, s.dedup_cluster_size))
    dropped = {r["index"]: (r["kept_index"], r["similarity"]) for r in old["dropped"]}
    m = s.dedup_neighbor_clusters
    assert_guard(guard(xd, threshold, res.labels, res.centroids, m, old["kept"], dropped))
    assert_same_json(new, old, DEDUP_SIM_TOL)


@pytest.mark.parametrize("method", ["exact", "auto"])
def test_http_dedup_exact_parity(monkeypatch, method):
    x, threshold = corpus(384), 0.95
    new, old = both(
        monkeypatch, "/dedup", {"vectors": b64(x), "threshold": threshold, "method": method}
    )
    assert new["meta"]["method"] == old["meta"]["method"] == "exact"
    assert new["meta"]["backend"] == "cpu"
    xd = decode_vectors(VectorsIn(**b64(x)), Settings(api_key="test-key"))
    labels, centroids = one_cluster(xd)
    dropped = {r["index"]: (r["kept_index"], r["similarity"]) for r in old["dropped"]}
    assert_guard(guard(xd, threshold, labels, centroids, 0, old["kept"], dropped))
    assert_same_json(new, old, DEDUP_SIM_TOL)


@pytest.mark.parametrize("fill", ["relevance", "round_robin"])
def test_http_diversify_cluster_parity(monkeypatch, fill):
    x = corpus(64)[:200]
    body = {
        "query": b64(x[:1]),
        "vectors": b64(x),
        "top_n": 12,
        "method": "cluster",
        "fill": fill,
    }
    new, old = both(monkeypatch, "/diversify", body)
    assert_same_json(new, old, CLUSTER_SIM_TOL)


def test_reference_is_the_v10_code():
    src = Path(ref.__file__).read_text(encoding="utf-8")
    assert "NumpyEmeans(" in src and "def dedup_hybrid" in src
    assert "def dedup_exact(" in src and "def _dedup_exact_gpu_impl" in src
