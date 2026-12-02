import httpx
import pytest
from dify_plugin.errors.model import CredentialsValidateFailedError

from tests.conftest import OPENAI_KEY, SIDECAR_KEY, creds
from tests.fakes import (
    make_dispatch_transport,
    make_sidecar_handler,
    make_tei_embed_handler,
    make_tei_rerank_handler,
)


def validate(model, credentials):
    model.validate_credentials("m", credentials)


def test_valid(model, sidecar_requests, embed_requests):
    validate(model, creds(doc_prefix="passage: "))
    assert [(p, m) for p, m, _ in sidecar_requests] == [("/health", None)]
    assert len(embed_requests) == 1 and embed_requests[0][1]["inputs"] == ["passage: ping"]


def test_sidecar_401(model):
    with pytest.raises(CredentialsValidateFailedError) as exc:
        validate(model, creds(api_key="wrong-key"))
    assert str(exc.value).startswith("sidecar:")
    assert "wrong-key" not in str(exc.value)


def test_sidecar_dns(monkeypatch, model):
    from models.rerank import rerank as module

    def fail(request):
        import socket

        err = httpx.ConnectError("x", request=request)
        err.__cause__ = socket.gaierror("nope")
        raise err

    monkeypatch.setattr(module, "_transport", httpx.MockTransport(fail))
    with pytest.raises(CredentialsValidateFailedError, match="^sidecar: DNS failure"):
        validate(model, creds())


def _model_with(monkeypatch, tei_handler):
    from models.rerank import rerank as module

    transport = make_dispatch_transport(
        {"emeans-server": make_sidecar_handler(SIDECAR_KEY), "tei": tei_handler}
    )
    monkeypatch.setattr(module, "_transport", transport)
    return module.EmeansDiversityRerankModel(model_schemas=[])


def test_embedding_404(monkeypatch, model):
    m = _model_with(monkeypatch, make_tei_embed_handler(fail=404))
    with pytest.raises(CredentialsValidateFailedError, match="^embedding endpoint:"):
        validate(m, creds())


def test_embedding_timeout(monkeypatch):
    m = _model_with(monkeypatch, make_tei_embed_handler(fail=httpx.ReadTimeout))
    with pytest.raises(CredentialsValidateFailedError, match="^embedding endpoint:"):
        validate(m, creds())


@pytest.mark.parametrize("payload", [[[]], [[1.0, float("nan")]]])
def test_embedding_bad_vector(monkeypatch, payload):
    import json

    m = _model_with(
        monkeypatch, lambda r: httpx.Response(200, content=json.dumps(payload).encode())
    )
    with pytest.raises(CredentialsValidateFailedError, match="^embedding endpoint:"):
        validate(m, creds())


@pytest.mark.parametrize("field", ["sidecar_url", "embedding_url"])
def test_bad_scheme_makes_no_request(model, sidecar_requests, embed_requests, field):
    with pytest.raises(CredentialsValidateFailedError, match="^configuration:"):
        validate(model, creds(**{field: "ftp://x"}))
    assert sidecar_requests == [] and embed_requests == []


@pytest.mark.parametrize("field", ["sidecar_url", "embedding_url", "upstream_url"])
@pytest.mark.parametrize("url", ["http://host\x00:8000", "http://exa\u200bmple:80"])
def test_url_httpx_refuses_is_configuration(model, sidecar_requests, embed_requests, field, url):
    extra = {"upstream_protocol": "tei"} if field == "upstream_url" else {}
    with pytest.raises(CredentialsValidateFailedError, match="^configuration:"):
        validate(model, creds(**{field: url}, **extra))
    assert sidecar_requests == [] and embed_requests == []


def test_keys_never_in_messages(model):
    cases = [
        creds(api_key="s3cret-key-123é"),
        creds(embedding_api_key=OPENAI_KEY + "é"),
        creds(embedding_url="ftp://x", embedding_api_key=OPENAI_KEY),
        creds(api_key="wrong-s3cret", embedding_api_key=OPENAI_KEY),
    ]
    for c in cases:
        with pytest.raises(CredentialsValidateFailedError) as exc:
            validate(model, c)
        text = str(exc.value)
        assert "s3cret" not in text and OPENAI_KEY not in text


def _model_with_upstream(monkeypatch, up_handler):
    from models.rerank import rerank as module

    transport = make_dispatch_transport(
        {
            "emeans-server": make_sidecar_handler(SIDECAR_KEY),
            "tei": make_tei_embed_handler(),
            "up": up_handler,
        }
    )
    monkeypatch.setattr(module, "_transport", transport)
    return module.EmeansDiversityRerankModel(model_schemas=[])


UP = {"upstream_protocol": "tei", "upstream_url": "http://up"}


def test_upstream_probe_ok(monkeypatch):
    reqs = []
    m = _model_with_upstream(monkeypatch, make_tei_rerank_handler(reqs))
    validate(m, creds(**UP))
    assert len(reqs) == 1 and reqs[0][1]["query"] == "ping" and len(reqs[0][1]["texts"]) == 2


@pytest.mark.parametrize("fail", [401, 500, httpx.ReadTimeout])
def test_upstream_probe_failure(monkeypatch, fail):
    m = _model_with_upstream(monkeypatch, make_tei_rerank_handler(fail=fail))
    with pytest.raises(CredentialsValidateFailedError) as exc:
        validate(m, creds(upstream_api_key="up-secret-key", **UP))
    assert str(exc.value).startswith("upstream rerank endpoint:")
    assert "up-secret-key" not in str(exc.value)


def test_upstream_probe_short_result(monkeypatch):
    m = _model_with_upstream(
        monkeypatch, lambda r: httpx.Response(200, json=[{"index": 0, "score": 0.5}])
    )
    with pytest.raises(CredentialsValidateFailedError, match="^upstream rerank endpoint:"):
        validate(m, creds(**UP))


def test_upstream_bad_url_is_configuration(model):
    with pytest.raises(CredentialsValidateFailedError, match="^configuration:"):
        validate(model, creds(upstream_protocol="tei", upstream_url="ftp://x"))
