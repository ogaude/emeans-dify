import pytest

from emeans_tools_lib.batching import (
    BudgetExceeded,
    EmbeddingError,
    batch_size_for,
    embed_all,
)

CAP = 5_242_880


def guarded(dim, log=None):
    def embed(texts):
        if log is not None:
            log.append(len(texts))
        assert len(texts) <= 32
        assert len(texts) * dim * 22.4 <= CAP
        return [[0.5] * dim for _ in texts]

    return embed


@pytest.mark.parametrize("dim", [384, 768, 1536, 3072, 4096])
def test_never_exceeds_cap(dim):
    texts = [f"t{i}" for i in range(2000)]
    rows = embed_all(texts, guarded(dim), time_budget_s=1e9)
    assert len(rows) == 2000


def test_batch_sizes():
    assert batch_size_for(384) == 32
    assert batch_size_for(3072) == 21
    assert batch_size_for(4096) == 15
    assert batch_size_for(10**9) == 1
    for dim, want in ((384, 32), (3072, 21), (4096, 15)):
        sizes: list[int] = []
        embed_all([str(i) for i in range(200)], guarded(dim, sizes), time_budget_s=1e9)
        assert sizes[0] == 8 and sizes[1] == want


def test_empty_makes_no_call():
    def boom(texts):
        raise AssertionError("no call expected")

    assert embed_all([], boom) == []


def test_count_mismatch():
    with pytest.raises(EmbeddingError, match="returned 31 vectors for 32 texts"):
        embed_all(["a"] * 32, lambda t: [[1.0]] * 31, probe=32)


def test_mixed_dims():
    calls = iter([[[1.0, 2.0]] * 8, [[1.0]] * 8])
    with pytest.raises(EmbeddingError, match="differing dimensions"):
        embed_all(["a"] * 16, lambda t: next(calls))
    with pytest.raises(EmbeddingError, match="differing dimensions"):
        embed_all(["a", "b"], lambda t: [[1.0, 2.0], [1.0]])


def test_exception_is_wrapped_and_truncated():
    def boom(texts):
        raise ValueError("x" * 500)

    with pytest.raises(EmbeddingError) as ei:
        embed_all(["a"], boom)
    msg = str(ei.value)
    assert msg.startswith("Embedding model call failed (ValueError): ")
    assert len(msg) == len("Embedding model call failed (ValueError): ") + 200


def test_time_budget_raises_early():
    now = [0.0]
    calls: list[int] = []

    def clock():
        return now[0]

    def slow(texts):
        calls.append(len(texts))
        now[0] += 20.0
        return [[0.5] * 384 for _ in texts]

    with pytest.raises(BudgetExceeded) as ei:
        embed_all([str(i) for i in range(2000)], slow, clock=clock)
    assert len(calls) == 2
    assert "needed for 2000 chunks" in str(ei.value)
    assert "about 600 s" in str(ei.value)
    assert "Lower max_chunks or split the document." in str(ei.value)
