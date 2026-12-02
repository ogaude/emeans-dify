import numpy as np
import pytest

from emeans_server.core.dedup import TOL, dedup_exact, groups_from_dropped


def naive(x, thr):
    kept, dropped = [], {}
    for j in range(len(x)):
        if kept:
            s = x[kept] @ x[j]
            k = int(s.argmax())
            if s[k] >= thr - TOL:
                dropped[j] = (kept[k], float(s[k]))
                continue
        kept.append(j)
    return kept, dropped


@pytest.mark.parametrize("block", [1, 7, 1024])
def test_equals_naive_leader_loop(clustered, block):
    x = clustered(3000, 64, 200, seed=1, noise=0.25)
    kept, dropped = dedup_exact(x, 0.9, block=block)
    nk, nd = naive(x, 0.9)
    assert kept == nk
    assert {j: v[0] for j, v in dropped.items()} == {j: v[0] for j, v in nd.items()}
    assert 0 < len(dropped) < len(x)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_chain_keeps_c():
    def at(deg):
        r = np.radians(deg)
        return [np.cos(r), np.sin(r), 0.0]

    # cos(16.3 deg) ~ 0.96 steps, so A-C is ~32.6 deg apart (~0.84)
    x = np.stack([_unit(at(0)), _unit(at(16.3)), _unit(at(32.6))])
    kept, dropped = dedup_exact(x, 0.95)
    assert kept == [0, 2]
    assert dropped[1][0] == 0


def test_threshold_monotonic(clustered):
    x = clustered(500, 32, 60, seed=3, noise=0.3)
    sets = [set(dedup_exact(x, t)[1]) for t in (0.80, 0.90, 0.99)]
    assert sets[2] <= sets[1] <= sets[0]


def test_shuffle_invariance_exact_duplicates(clustered):
    base = clustered(40, 16, 40, seed=5, noise=1.0)
    x = np.concatenate([base, base[:15], base[:5]])
    rng = np.random.default_rng(0)
    kept, _ = dedup_exact(x, 0.999)
    perm = rng.permutation(len(x))
    kept2, _ = dedup_exact(x[perm], 0.999)
    content = {x[i].tobytes() for i in kept}
    content2 = {x[perm][i].tobytes() for i in kept2}
    assert content == content2
    assert len(content) == 40


def test_exact_duplicates_dropped_at_one():
    v = _unit([0.3, 0.5, 0.7, 0.11])
    x = np.stack([v, v, v])
    kept, dropped = dedup_exact(x, 1.0)
    assert kept == [0] and set(dropped) == {1, 2}
    assert all(-1.0 <= s <= 1.0 for _, s in dropped.values())


def test_tiny_inputs():
    assert dedup_exact(np.empty((0, 4), np.float32), 0.9) == ([], {})
    assert dedup_exact(np.ones((1, 4), np.float32) / 2, 0.9) == ([0], {})


def test_groups_from_dropped():
    kept = [0, 1, 5]
    dropped = {3: (0, 0.97), 2: (0, 0.99), 4: (1, 0.96)}
    groups = groups_from_dropped(kept, dropped)
    assert groups == [
        {
            "kept_index": 0,
            "members": [{"index": 2, "similarity": 0.99}, {"index": 3, "similarity": 0.97}],
        },
        {"kept_index": 1, "members": [{"index": 4, "similarity": 0.96}]},
    ]
