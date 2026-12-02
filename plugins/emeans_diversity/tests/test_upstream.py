import json

import httpx
import pytest

from emeans_diversity_lib.config import ConfigError, parse_config
from emeans_diversity_lib.endpoints import (
    EndpointHTTPError,
    EndpointResponseError,
    EndpointTimeoutError,
    UpstreamReranker,
)
from tests.conftest import creds
from tests.fakes import make_cohere_rerank_handler, make_tei_rerank_handler

KEY = "up-key-789"
TEXTS = ["a", "b", "c"]


def client(protocol, handler, key=None, model="rr-1"):
    return UpstreamReranker(
        protocol,
        "http://up/v1" if protocol == "cohere" else "http://up",
        model if protocol == "cohere" else None,
        key,
        timeout=2.0,
        transport=httpx.MockTransport(handler),
    )


def test_cohere_body_and_sorting():
    reqs = []
    c = client("cohere", make_cohere_rerank_handler(reqs, scores=[0.1, 0.9, 0.5]))
    assert c.rerank("q", TEXTS) == [(1, 0.9), (2, 0.5), (0, 0.1)]
    path, body, headers = reqs[0]
    assert path == "/v1/rerank"
    assert body == {
        "model": "rr-1",
        "query": "q",
        "documents": TEXTS,
        "top_n": 3,
        "return_documents": False,
    }
    assert "authorization" not in headers


def test_cohere_bearer_when_key():
    reqs = []
    client("cohere", make_cohere_rerank_handler(reqs, api_key=KEY), key=KEY).rerank("q", TEXTS)
    assert reqs[0][2]["authorization"] == f"Bearer {KEY}"


def test_tei_body():
    reqs = []
    c = client("tei", make_tei_rerank_handler(reqs, scores=[0.3, 0.2, 0.8]))
    assert c.rerank("q", TEXTS) == [(2, 0.8), (0, 0.3), (1, 0.2)]
    path, body, _ = reqs[0]
    assert path == "/rerank"
    assert body == {
        "query": "q",
        "texts": TEXTS,
        "return_text": False,
        "raw_scores": False,
        "truncate": True,
    }


def raw(payload):
    return lambda r: httpx.Response(200, content=json.dumps(payload).encode())


@pytest.mark.parametrize(
    "protocol,payload",
    [
        ("tei", [{"index": 0, "score": 1.0}, {"index": 0, "score": 0.5}]),
        ("tei", [{"index": 5, "score": 1.0}]),
        ("tei", [{"index": -1, "score": 1.0}]),
        ("tei", [{"index": True, "score": 1.0}]),
        ("tei", [{"index": 0}]),
        ("tei", [{"index": 0, "score": "x"}]),
        ("tei", {"results": []}),
        ("cohere", {"results": [{"index": 0}]}),
        (
            "cohere",
            {"results": [{"index": 1, "relevance_score": 1}, {"index": 1, "relevance_score": 2}]},
        ),
        ("cohere", [{"index": 0, "relevance_score": 1}]),
        ("cohere", {"nope": 1}),
    ],
)
def test_bad_shapes(protocol, payload):
    with pytest.raises(EndpointResponseError) as exc:
        client(protocol, raw(payload)).rerank("q", TEXTS)
    assert str(exc.value).startswith("upstream rerank endpoint:")


@pytest.mark.parametrize("content", [b"{not json", b'[{"index": 0, "score": NaN}]'])
def test_non_json_and_nan(content):
    with pytest.raises(EndpointResponseError):
        client("tei", lambda r: httpx.Response(200, content=content)).rerank("q", TEXTS)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_sanitised(status):
    c = client("cohere", make_cohere_rerank_handler(fail=status), key=KEY)
    with pytest.raises(EndpointHTTPError) as exc:
        c.rerank("q", TEXTS)
    assert exc.value.status == status
    assert str(exc.value).startswith("upstream rerank endpoint:")
    assert KEY not in str(exc.value) and "fail" not in str(exc.value)


def test_timeout():
    with pytest.raises(EndpointTimeoutError, match="^upstream rerank endpoint:"):
        client("tei", make_tei_rerank_handler(fail=httpx.ReadTimeout)).rerank("q", TEXTS)


def test_config_none_ignores_upstream_fields():
    cfg = parse_config(creds(upstream_url="ftp://x", upstream_protocol="none"))
    assert cfg.upstream_protocol == "none" and cfg.upstream_url is None


def test_config_cohere_needs_model():
    with pytest.raises(ConfigError, match="model"):
        parse_config(creds(upstream_protocol="cohere", upstream_url="http://up/v1"))


def test_config_bad_url():
    with pytest.raises(ConfigError, match="^Invalid upstream rerank URL:"):
        parse_config(creds(upstream_protocol="tei", upstream_url="ftp://x"))
    with pytest.raises(ConfigError, match="^Invalid upstream rerank URL:"):
        parse_config(creds(upstream_protocol="tei"))


def test_config_ok():
    cfg = parse_config(
        creds(
            upstream_protocol="cohere",
            upstream_url="http://up/v1/",
            upstream_model="m",
            upstream_api_key=" k ",
        )
    )
    assert (cfg.upstream_url, cfg.upstream_model, cfg.upstream_api_key) == (
        "http://up/v1",
        "m",
        "k",
    )
