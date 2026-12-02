import numpy as np
import pytest

import gen
import realset

TEXT = """Header junk
*** START OF THE PROJECT GUTENBERG EBOOK X ***

{p1}
wrapped over
lines

short

{p2}

{p1}

*** END OF THE PROJECT GUTENBERG EBOOK X ***
Footer {p3}
""".format(p1="alpha " * 40, p2="beta " * 50, p3="gamma " * 50)


def test_split_paragraphs_strips_and_filters():
    paras = realset.split_paragraphs(TEXT)
    assert paras == realset.split_paragraphs(TEXT)
    assert all(200 <= len(p) <= 1000 for p in paras)
    assert not any("gamma" in p or "Header" in p for p in paras)
    assert "\n" not in paras[0]
    assert len(paras) == 3


def test_select_dedups_and_is_deterministic():
    items = [(1, f"para {i} " * 30) for i in range(50)] + [(1, "para 0 " * 30)]
    a = realset.select(items, n=20, seed=7)
    assert a == realset.select(items, n=20, seed=7)
    assert len(a) == 20
    assert len({t for _, t in a}) == 20
    assert len(realset.select(items, n=100, seed=7)) == 50


def test_load_dataset_missing_cache_names_embed(tmp_path, monkeypatch):
    monkeypatch.setattr(realset, "EMBEDDINGS", tmp_path / "none.npy")
    with pytest.raises(FileNotFoundError, match="realset.py embed"):
        gen.load_dataset("realset", 10, 768, 1)


def test_load_dataset_returns_unit_rows(tmp_path, monkeypatch):
    x = gen.make_mixture(200, 768, seed=1)
    path = tmp_path / "e.npy"
    np.save(path, x)
    monkeypatch.setattr(realset, "EMBEDDINGS", path)
    sub = gen.load_dataset("realset", 50, 768, 3)
    assert sub.dtype == np.float32 and sub.shape == (50, 768)
    assert np.allclose(np.linalg.norm(sub, axis=1), 1.0, atol=1e-5)
