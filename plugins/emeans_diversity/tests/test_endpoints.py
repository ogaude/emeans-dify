import json

import httpx
import pytest

from emeans_diversity_lib.endpoints import (
    EMBED_BATCH,
    EmbeddingClient,
    EndpointConnectionError,
    EndpointError,
    EndpointHTTPError,
    EndpointResponseError,
    EndpointTimeoutError,
)
from tests.fakes import (
    make_dispatch_transport,
    make_openai_embed_handler,
    make_tei_embed_handler,
)

KEY = "emb-key-456"


def client(protocol, handler, host, key=None, model="m"):
    transport = make_dispatch_transport({host: handler})
    url = f"http://{host}" + ("/v1" if protocol == "openai" else "")
    return EmbeddingClient(protocol, url, model, key, timeout=5.0, transport=transport)


def raw_client(protocol, fn):
    return EmbeddingClient(
        protocol, "http://h", "m", KEY, timeout=5.0, transport=httpx.MockTransport(fn)
    )


def test_tei_request_shape():
    seen = []
    c = client("tei", make_tei_embed_handler(seen), "tei")
    vecs = c.embed(["a", "b"])
    assert len(vecs) == 2
    path, body, _ = seen[0]
    assert path == "/embed" and body == {"inputs": ["a", "b"], "normalize": True, "truncate": True}


def test_batching():
    seen = []
    c = client("tei", make_tei_embed_handler(seen), "tei")
    assert len(c.embed([f"t{i}" for i in range(70)])) == 70
    assert [len(b["inputs"]) for _, b, _ in seen] == [EMBED_BATCH, EMBED_BATCH, 6]


def test_openai_request_shape_and_order():
    seen = []
    c = client("openai", make_openai_embed_handler(seen, shuffle=True), "oai", key=KEY)
    vecs = c.embed(["alpha", "beta"])
    path, body, headers = seen[0]
    assert path == "/v1/embeddings"
    assert body == {"model": "m", "input": ["alpha", "beta"], "encoding_format": "float"}
    assert headers["authorization"] == f"Bearer {KEY}"
    from tests.fakes import fake_embed

    assert vecs[0] == fake_embed("alpha") and vecs[1] == fake_embed("beta")


def test_no_auth_header_without_key():
    seen = []
    client("tei", make_tei_embed_handler(seen), "tei").embed(["a"])
    assert "authorization" not in seen[0][2]


@pytest.mark.parametrize(
    "payload",
    [
        [[0.1, 0.2]],  # wrong count for 2 inputs
        [[0.1, 0.2], [0.1]],  # ragged
        [[0.1, float("nan")], [0.1, 0.2]],
        [[0.1, float("inf")], [0.1, 0.2]],
        [[0.1, 1e39], [0.1, 0.2]],  # finite double, but inf once packed as float32
        [[0.1, -1e39], [0.1, 0.2]],
        {"a": 1},
        "text",
        [[], []],
    ],
)
def test_bad_shapes(payload):
    c = raw_client("tei", lambda r: httpx.Response(200, content=json.dumps(payload)))
    with pytest.raises(EndpointResponseError):
        c.embed(["a", "b"])


def test_non_json():
    c = raw_client("tei", lambda r: httpx.Response(200, content=b"<html>secret body</html>"))
    with pytest.raises(EndpointResponseError) as exc:
        c.embed(["a"])
    assert "secret body" not in str(exc.value)


def test_timeout_and_connect():
    def boom(exc):
        def fn(request):
            raise exc("x", request=request)

        return fn

    with pytest.raises(EndpointTimeoutError):
        raw_client("tei", boom(httpx.ReadTimeout)).embed(["a"])
    with pytest.raises(EndpointConnectionError):
        raw_client("tei", boom(httpx.ConnectError)).embed(["a"])


def test_redirect():
    c = raw_client("tei", lambda r: httpx.Response(302, headers={"location": "http://x/"}))
    with pytest.raises(EndpointError, match="redirect"):
        c.embed(["a"])


@pytest.mark.parametrize("status", [401, 413, 422, 429, 500])
def test_http_errors_sanitised(status):
    c = raw_client(
        "tei", lambda r: httpx.Response(status, json={"error": f"leak {KEY} sidecar body"})
    )
    with pytest.raises(EndpointHTTPError) as exc:
        c.embed(["a"])
    msg = str(exc.value)
    assert exc.value.status == status and f"HTTP {status}" in msg
    assert KEY not in msg and "leak" not in msg and "sidecar" not in msg.lower()
    assert msg.startswith("embedding endpoint:")


def _oai_response(indices):
    data = [
        {"object": "embedding", "index": i, "embedding": [float(n + 1), 0.5]}
        for n, i in enumerate(indices)
    ]
    return lambda r: httpx.Response(200, json={"object": "list", "data": data})


@pytest.mark.parametrize(
    "indices",
    [
        [0, 0],  # duplicate
        [1, 1],
        [1, 2],  # shifted / out of range
        [0, 2],  # gap
        [-1, 0],
        [0],  # missing one
        [0, 1, 2],  # extra
        [False, True],  # bool is not an index
        [0, "1"],
        [0, None],
    ],
)
def test_openai_bad_indices_rejected(indices):
    # WR-02: invalid indices must never silently mis-assign vectors to chunks.
    c = raw_client("openai", _oai_response(indices))
    with pytest.raises(EndpointResponseError):
        c.embed(["a", "b"])


def test_openai_shuffled_valid_indices_reordered():
    # A valid permutation is accepted and put back in input order.
    c = raw_client("openai", _oai_response([2, 0, 1]))
    vecs = c.embed(["a", "b", "c"])
    assert vecs == [[2.0, 0.5], [3.0, 0.5], [1.0, 0.5]]
