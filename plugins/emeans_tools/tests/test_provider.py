"""Credential validation matrix: each failure class reaches the form as a distinct message."""

import socket

import httpx
import pytest
from dify_plugin.errors.tool import ToolProviderCredentialValidationError

from emeans_tools_lib.client import EmeansClient
from provider import emeans as provider_module
from provider.emeans import EmeansProvider
from tests.fakes import make_sidecar_handler

KEY = "s3cret-key-123"
URL = "http://emeans-server:8000"


def _dns(request):
    try:
        raise socket.gaierror(-2, "Name or service not known")
    except socket.gaierror as g:
        raise httpx.ConnectError("x") from g


def _raise(exc):
    def h(request):
        raise exc

    return h


def _resp(code, **kw):
    return lambda request: httpx.Response(code, **kw)


CASES = [
    ("DNS failure", URL, _dns),
    ("Connection failed", URL, _raise(httpx.ConnectError("refused"))),
    ("API key rejected", URL, make_sidecar_handler("other")),
    ("Proxy blocked", URL, _resp(403, headers={"Server": "squid/6.10"})),
    ("Timeout", URL, _raise(httpx.ConnectTimeout("t"))),
    ("Timeout", URL, _raise(httpx.ReadTimeout("t"))),
    ("Redirect refused", URL, _resp(302, headers={"location": "http://x/"})),
    ("Sidecar error: HTTP 500", URL, _resp(500, json={"error": {"code": "e", "message": "m"}})),
    ("Sidecar error", URL, _resp(200, text="<html></html>")),
    ("Invalid sidecar URL", "ftp://emeans-server", make_sidecar_handler(KEY)),
    ("Invalid sidecar URL", "http://u:pw@emeans-server:8000", make_sidecar_handler(KEY)),
]


def provider_with(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        provider_module,
        "_client_factory",
        lambda c: EmeansClient.from_credentials(c, transport=transport),
    )
    return EmeansProvider()


@pytest.mark.parametrize(("prefix", "url", "handler"), CASES)
def test_failure_classes(monkeypatch, prefix, url, handler):
    p = provider_with(monkeypatch, handler)
    with pytest.raises(ToolProviderCredentialValidationError) as ei:
        p._validate_credentials({"sidecar_url": url, "api_key": KEY})
    assert str(ei.value).startswith(prefix)
    assert KEY not in str(ei.value) and "pw" not in str(ei.value)


def test_valid(monkeypatch):
    p = provider_with(monkeypatch, make_sidecar_handler(KEY))
    p._validate_credentials({"sidecar_url": URL, "api_key": KEY})


@pytest.mark.parametrize(
    ("creds", "prefix"),
    [
        ({"api_key": KEY}, "Invalid sidecar URL"),
        ({"sidecar_url": " ", "api_key": KEY}, "Invalid sidecar URL"),
        ({"sidecar_url": URL}, "API key is required"),
        ({"sidecar_url": URL, "api_key": ""}, "API key is required"),
    ],
)
def test_missing_keys(creds, prefix):
    with pytest.raises(ToolProviderCredentialValidationError) as ei:
        EmeansProvider()._validate_credentials(creds)
    assert str(ei.value).startswith(prefix)


@pytest.mark.parametrize("raw", [f"{KEY} ", f"{KEY}\n", f"  {KEY}\r\n", f"\t{KEY}"])
def test_key_with_surrounding_whitespace_is_stripped(monkeypatch, raw):
    # WR-04: used to surface as "Connection failed" (h11 rejects trailing whitespace).
    p = provider_with(monkeypatch, make_sidecar_handler(KEY))
    p._validate_credentials({"sidecar_url": URL, "api_key": raw})


@pytest.mark.parametrize(
    "bad",
    ["s3cret-été-key", "s3cret–key", "s3cret\tkey", "s3cret\x00key", "s3cret\x7fkey"],
)
def test_key_not_printable_ascii_is_rejected_without_echo(monkeypatch, bad):
    p = provider_with(monkeypatch, make_sidecar_handler(KEY))
    with pytest.raises(ToolProviderCredentialValidationError) as ei:
        p._validate_credentials({"sidecar_url": URL, "api_key": bad})
    msg = str(ei.value)
    assert msg.startswith("API key is invalid")
    assert "s3cret" not in msg and "position" not in msg
    assert not any(c in msg for c in bad if not (" " <= c <= "~"))
    assert all(" " <= c <= "~" for c in msg)
