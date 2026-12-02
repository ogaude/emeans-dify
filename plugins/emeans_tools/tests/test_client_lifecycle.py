"""Every tool and the provider close their sidecar client; the diversify tool checks the selection."""

import httpx
import pytest

from emeans_tools_lib.client import EmeansClient, SidecarError
from provider import emeans as provider_module
from provider.emeans import EmeansProvider
from tests.fakes import make_mock_transport, make_sidecar_handler, make_stub_session
from tools import emeans_cluster, emeans_dedup, emeans_diversify

MODEL = {
    "provider": "tei",
    "model": "bge-small",
    "model_type": "text-embedding",
    "type": "model-selector",
}
CREDS = {"sidecar_url": "http://emeans-server:8000", "api_key": "k"}
TEXTS = ["alpha one", "alpha two", "zebra one", "zebra two"]
KR = [{"metadata": {"score": 0.5}, "title": f"t{i}", "content": t} for i, t in enumerate(TEXTS)]


def tracking_factory(monkeypatch, module, transport):
    made: list[EmeansClient] = []

    def factory(creds):
        client = EmeansClient.from_credentials(creds, transport=transport)
        made.append(client)
        return client

    monkeypatch.setattr(module, "_client_factory", factory)
    return made


def run(tool, params):
    return list(tool._invoke(params))


@pytest.mark.parametrize(
    ("module", "cls_name", "params"),
    [
        (emeans_dedup, "EmeansDedup", {"chunks": TEXTS, "embedding_model": MODEL}),
        (emeans_cluster, "EmeansCluster", {"chunks": TEXTS, "embedding_model": MODEL}),
        (
            emeans_diversify,
            "EmeansDiversify",
            {"retrieval_results": KR, "query": "alpha", "embedding_model": MODEL, "top_n": 2},
        ),
    ],
)
def test_tools_close_their_client(monkeypatch, module, cls_name, params):
    made = tracking_factory(monkeypatch, module, make_mock_transport(make_sidecar_handler("k")))
    tool = getattr(module, cls_name).from_credentials(CREDS, user_id="u")
    tool.session = make_stub_session()
    assert run(tool, params)
    assert made, "the tool never built a client"
    assert all(c._client.is_closed for c in made)


def test_provider_closes_its_client(monkeypatch):
    made = tracking_factory(
        monkeypatch, provider_module, make_mock_transport(make_sidecar_handler("k"))
    )
    EmeansProvider()._validate_credentials(CREDS)
    assert made and all(c._client.is_closed for c in made)


@pytest.mark.parametrize(
    "body",
    [
        {"selected": [99], "relevance": [0.5]},
        {"selected": [0, 0], "relevance": [0.5, 0.4]},
        {"selected": [True], "relevance": [0.5]},
        {"selected": [0, 1], "relevance": [0.5]},
        {"selected": None, "relevance": []},
    ],
)
def test_diversify_rejects_invalid_selection(monkeypatch, body):
    inner = make_sidecar_handler("k")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/diversify"):
            return httpx.Response(200, json={**body, "meta": {}})
        return inner(request)

    made = tracking_factory(monkeypatch, emeans_diversify, make_mock_transport(handler))
    tool = emeans_diversify.EmeansDiversify.from_credentials(CREDS, user_id="u")
    tool.session = make_stub_session()
    params = {"retrieval_results": KR, "query": "alpha", "embedding_model": MODEL, "top_n": 2}
    with pytest.raises(SidecarError, match="invalid selection"):
        run(tool, params)
    assert all(c._client.is_closed for c in made)
