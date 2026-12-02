import numpy as np

import scorer


def _brute(x, c):
    cu = c / np.linalg.norm(c, axis=1, keepdims=True)
    return float(np.sum(1.0 - (x @ cu.T).max(axis=1)))


def test_matches_bruteforce_and_block_invariant():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = rng.normal(size=(20, 64)).astype(np.float32) * 3.0
    ref = _brute(x, c)
    v7 = scorer.spherical_inertia(x, c, block=7)
    v8192 = scorer.spherical_inertia(x, c, block=8192)
    assert abs(v7 - ref) / ref < 1e-3
    assert abs(v8192 - ref) / ref < 1e-3
    assert abs(v7 - v8192) / ref < 1e-3


def test_assign_labels_consistent():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels = scorer.assign_labels(x, x[:5], block=9)
    assert labels.shape == (100,)
    assert list(labels[:5]) == [0, 1, 2, 3, 4]
