"""Simulate Dify's post-processing of rerank results (rerank_model.py `run`).

Dify keeps results with score >= threshold, re-sorts by score descending, truncates to top_n and
takes the text from the result. Every mode must survive that and keep the intended order.
"""

import httpx
import pytest

from tests.conftest import SIDECAR_KEY, build_model, creds
from tests.fakes import make_sidecar_handler, make_tei_embed_handler, make_tei_rerank_handler
from tests.test_rerank_invoke import DOCS, invoke

UP = {"upstream_protocol": "tei", "upstream_url": "http://up"}
UP_SCORES = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7]


def dify_post_process(result, docs, top_n, threshold=0.0):
    kept = [d for d in result.docs if threshold is None or d.score >= threshold]
    kept.sort(key=lambda d: d.score, reverse=True)  # stable
    if top_n:
        kept = kept[:top_n]
    return [(d.index, d.score, d.text) for d in kept]


def check(result, docs, top_n):
    intended = [d.index for d in result.docs]
    after = dify_post_process(result, docs, top_n)
    assert [i for i, _, _ in after] == intended
    assert all(text == docs[i] for i, _, text in after)
    return intended


def test_diversified(model):
    result = invoke(model, creds(), top_n=3)
    assert len(check(result, DOCS, 3)) == 3


def test_all_mode(model):
    result = invoke(model, creds(), top_n=None)
    assert len(check(result, DOCS, None)) == 6


def test_fallback_placeholder(monkeypatch):
    m = build_model(monkeypatch, tei=make_tei_embed_handler(fail=500))
    result = invoke(m, creds(), top_n=4)
    assert check(result, DOCS, 4) == [0, 1, 2, 3]


def test_fallback_upstream(monkeypatch):
    m = build_model(
        monkeypatch,
        up=make_tei_rerank_handler(scores=UP_SCORES),
        **{"emeans-server": lambda r: httpx.Response(500, json={})},
    )
    result = invoke(m, creds(**UP), top_n=3)
    assert check(result, DOCS, 3) == [1, 3, 5]


def test_diversified_with_upstream_scores(monkeypatch):
    m = build_model(
        monkeypatch,
        up=make_tei_rerank_handler(scores=UP_SCORES),
        **{"emeans-server": make_sidecar_handler(SIDECAR_KEY)},
    )
    result = invoke(m, creds(**UP), top_n=3)
    assert len(check(result, DOCS, 3)) == 3
    for d in result.docs:
        assert d.score == pytest.approx(UP_SCORES[d.index])
