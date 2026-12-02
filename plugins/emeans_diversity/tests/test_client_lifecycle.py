"""WR-03: every httpx.Client the model builds is closed, and embedding batches share one client."""

import httpx
import pytest

from emeans_diversity_lib.client import EmeansClient
from emeans_diversity_lib.endpoints import EmbeddingClient, UpstreamReranker
from tests.conftest import SIDECAR_KEY, build_model, creds
from tests.fakes import (
    make_dispatch_transport,
    make_sidecar_handler,
    make_tei_embed_handler,
    make_tei_rerank_handler,
)
from tests.test_rerank_invoke import DOCS, invoke

UP = {"upstream_protocol": "tei", "upstream_url": "http://up"}


@pytest.fixture
def clients(monkeypatch) -> list[httpx.Client]:
    """Record every httpx.Client built while the test runs."""
    made: list[httpx.Client] = []

    class Tracking(httpx.Client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(httpx, "Client", Tracking)
    return made


def _hosts(clients):
    return [str(c.base_url.host) for c in clients]


def test_diversified_closes_every_client(model, clients):
    result = invoke(model, creds(), top_n=2)
    assert len(result.docs) == 2
    assert sorted(_hosts(clients)) == ["emeans-server", "tei"]
    assert all(c.is_closed for c in clients)


def test_many_batches_share_one_embedding_client(model, clients, embed_requests):
    docs = [f"{DOCS[i % len(DOCS)]} {i}" for i in range(70)]
    invoke(model, creds(), docs=docs, top_n=None)
    assert len(embed_requests) == 3  # 71 texts in batches of 32
    assert _hosts(clients).count("tei") == 1
    assert all(c.is_closed for c in clients)


def test_upstream_and_fallback_close_every_client(monkeypatch, clients):
    m = build_model(
        monkeypatch,
        up=make_tei_rerank_handler(scores=[0.1, 0.9, 0.2, 0.8, 0.3, 0.7]),
        tei=make_tei_embed_handler(fail=500),
    )
    result = invoke(m, creds(**UP), top_n=3)
    assert len(result.docs) == 3
    assert "up" in _hosts(clients)
    assert clients and all(c.is_closed for c in clients)


def test_validate_credentials_closes_every_client(monkeypatch, clients):
    m = build_model(monkeypatch, up=make_tei_rerank_handler())
    m.validate_credentials("m", creds(**UP))
    assert sorted(_hosts(clients)) == ["emeans-server", "tei", "up"]
    assert all(c.is_closed for c in clients)


def test_context_managers_close():
    transport = make_dispatch_transport(
        {
            "emeans-server": make_sidecar_handler(SIDECAR_KEY),
            "tei": make_tei_embed_handler(),
            "up": make_tei_rerank_handler(),
        }
    )
    with EmeansClient("http://emeans-server:8000", SIDECAR_KEY, transport=transport) as s:
        s.health()
    with EmbeddingClient("tei", "http://tei", None, None, timeout=5, transport=transport) as e:
        e.embed(["a"])
    with UpstreamReranker("tei", "http://up", None, None, timeout=5, transport=transport) as u:
        u.rerank("q", ["a", "b"])
    for c in (s, e, u):
        assert c._client.is_closed
        c.close()  # idempotent
