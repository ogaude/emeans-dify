import numpy as np

import gen


def test_same_seed_same_bytes():
    a = gen.make_mixture(300, 64, seed=3)
    b = gen.make_mixture(300, 64, seed=3)
    assert a.dtype == np.float32
    assert a.tobytes() == b.tobytes()
    assert gen.make_mixture(300, 64, seed=4).tobytes() != a.tobytes()


def test_unit_norm_and_contrast():
    x = gen.make_mixture(2000, 768, seed=1)
    assert np.all(np.abs(np.linalg.norm(x, axis=1) - 1.0) < 1e-5)
    s = x @ x.T
    iu = np.triu_indices(len(x), k=1)
    mean_cos = float(s[iu].mean())
    assert 0.25 <= mean_cos <= 0.55


def test_chunking_is_deterministic_per_chunk_size():
    a = gen.make_mixture(500, 32, seed=2, chunk=128)
    b = gen.make_mixture(500, 32, seed=2, chunk=128)
    assert a.tobytes() == b.tobytes()


def test_params_recorded():
    p = gen.params()
    assert p["generator"] == gen.GENERATOR_VERSION
    assert p["a"] == gen.A and p["b"] == gen.B
