"""Live tests against a running CPU sidecar. Run with:

EMEANS_LIVE_URL=http://127.0.0.1:18000 EMEANS_LIVE_KEY=live-key uv run pytest -q -m live

Only the sidecar host goes to the network; the embedding endpoint is faked in-process.
"""

import os

import httpx
import pytest

from emeans_diversity_lib.client import EmeansClient
from emeans_diversity_lib.packing import pack_f32
from tests.fakes import fake_embed, make_tei_embed_handler
from tests.test_rerank_invoke import DOCS, QUERY

URL = os.environ.get("EMEANS_LIVE_URL")
KEY = os.environ.get("EMEANS_LIVE_KEY")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not (URL and KEY), reason="EMEANS_LIVE_URL / EMEANS_LIVE_KEY not set"),
]


@pytest.fixture
def live_model(monkeypatch):
    from models.rerank import rerank as module

    real = httpx.HTTPTransport()
    fake = make_tei_embed_handler()

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == "tei":
            return fake(request)
        return real.handle_request(request)

    monkeypatch.setattr(module, "_transport", httpx.MockTransport(route))
    return module.EmeansDiversityRerankModel(model_schemas=[])


def credentials(**extra) -> dict:
    base = {
        "sidecar_url": URL,
        "api_key": KEY,
        "embedding_protocol": "tei",
        "embedding_url": "http://tei:80",
    }
    base.update(extra)
    return base


@pytest.mark.parametrize("method", ["cluster", "mmr"])
def test_invoke_against_real_sidecar(live_model, method):
    result = live_model._invoke(
        model="m", credentials=credentials(method=method), query=QUERY, docs=DOCS, top_n=2
    )
    assert len(result.docs) == 2
    assert len({d.index for d in result.docs}) == 2
    for d in result.docs:
        assert 0 <= d.index < len(DOCS) and d.text == DOCS[d.index]
        assert -1.0 <= d.score <= 1.0 + 1e-6
    assert all(d.score != 1.0 - r * 1e-4 for r, d in enumerate(result.docs))  # not a fallback


def test_validate_credentials_against_real_sidecar(live_model):
    live_model.validate_credentials("m", credentials())


def test_round_robin_fill_accepted():
    vectors = [fake_embed(d) for d in DOCS]
    body = EmeansClient(URL, KEY).diversify(
        pack_f32([fake_embed(QUERY)]),
        pack_f32(vectors),
        top_n=4,
        method="cluster",
        k=2,
        fill="round_robin",
    )
    assert len(body["selected"]) == 4 and len(set(body["selected"])) == 4
    assert body["meta"]["fill_used"] == "round_robin"
