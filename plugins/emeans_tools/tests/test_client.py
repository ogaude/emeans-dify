"""Error matrix and URL policy of the sidecar client."""

import json
import socket

import httpx
import pytest

from emeans_tools_lib.client import (
    EmeansClient,
    SidecarAuthError,
    SidecarConnectionError,
    SidecarDNSError,
    SidecarError,
    SidecarHTTPError,
    SidecarProxyError,
    SidecarRedirectError,
    SidecarTimeoutError,
    SidecarURLError,
    check_header_key,
    parse_base_url,
)
from emeans_tools_lib.packing import pack_f32

KEY = "s3cret-key-123"
URL = "http://emeans-server:8000"


def make(handler, url=URL, **kw):
    return EmeansClient(url, KEY, transport=httpx.MockTransport(handler), **kw)


def gaierror_handler(request):
    try:
        raise socket.gaierror(-2, "Name or service not known")
    except socket.gaierror as g:
        raise httpx.ConnectError("lookup failed") from g


def refused(request):
    raise httpx.ConnectError("refused")


def connect_timeout(request):
    raise httpx.ConnectTimeout("t")


def read_timeout(request):
    raise httpx.ReadTimeout("t")


def status(code, **kw):
    return lambda request: httpx.Response(code, **kw)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://x",
        "file:///etc/passwd",
        "emeans-server:8000",
        "http://user:pw@host:8000",
        "http://host:8000/#frag",
        "http://host:8000/?q=1",
        "http://",
        "http://host\x00:8000",  # urlsplit accepts these; httpx.InvalidURL used to escape
        "http://host:8000/a\x7fb",
        "http://exa\u200bmple:8000",
    ],
)
def test_bad_urls_rejected(url):
    with pytest.raises(SidecarURLError) as ei:
        EmeansClient(url, KEY)
    assert str(ei.value).startswith("Invalid sidecar URL")
    assert "pw" not in str(ei.value) and KEY not in str(ei.value)


def test_good_urls_accepted():
    seen = []

    def h(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"status": "ok", "service": "emeans-server"})

    make(h, "http://emeans-server:8000/").health()
    make(h, "https://10.0.0.5/prefix").health()
    assert seen == ["http://emeans-server:8000/health", "https://10.0.0.5/prefix/health"]


def test_dns_failure():
    with pytest.raises(SidecarDNSError) as ei:
        make(gaierror_handler).health()
    msg = str(ei.value)
    assert msg.startswith("DNS failure") and "emeans-server" in msg and "Docker" in msg


def test_refused_is_not_dns():
    with pytest.raises(SidecarConnectionError) as ei:
        make(refused).health()
    assert not isinstance(ei.value, SidecarDNSError)
    assert str(ei.value).startswith("Connection failed")


def test_real_unresolvable_host():
    c = EmeansClient(
        "http://emeans-test.invalid:8000", KEY, timeout=httpx.Timeout(5.0, connect=2.0)
    )
    with pytest.raises(SidecarDNSError):
        c.health()


def test_timeouts():
    with pytest.raises(SidecarTimeoutError) as ei:
        make(connect_timeout).health()
    assert "connect timeout" in str(ei.value)
    with pytest.raises(SidecarTimeoutError) as ei:
        make(read_timeout).health()
    assert "no response" in str(ei.value) and "connect timeout" not in str(ei.value)


def test_401():
    with pytest.raises(SidecarAuthError):
        make(status(401)).health()


@pytest.mark.parametrize(
    "hdr", [{"Server": "squid/6.10"}, {"X-Squid-Error": "ERR_ACCESS_DENIED 0"}]
)
def test_proxy_403(hdr):
    with pytest.raises(SidecarProxyError) as ei:
        make(status(403, headers=hdr, text="<html>denied</html>")).health()
    assert "NO_PROXY" in str(ei.value) and str(ei.value).startswith("Proxy blocked")


def test_403_envelope_is_not_proxy():
    h = status(403, json={"error": {"code": "forbidden", "message": "no"}})
    with pytest.raises(SidecarHTTPError) as ei:
        make(h).health()
    assert not isinstance(ei.value, SidecarProxyError) and ei.value.status == 403


def test_redirect_not_followed():
    calls = []

    def h(request):
        calls.append(request)
        return httpx.Response(302, headers={"location": "http://evil/"})

    with pytest.raises(SidecarRedirectError) as ei:
        make(h).health()
    assert len(calls) == 1 and str(ei.value).startswith("Redirect refused")


def test_500_envelope_and_html():
    h = status(500, json={"error": {"code": "internal", "message": "boom"}})
    with pytest.raises(SidecarHTTPError) as ei:
        make(h).health()
    assert ei.value.status == 500 and ei.value.code == "internal"
    assert str(ei.value).startswith("Sidecar error: HTTP 500 (internal)")

    html = "<html>" + "x" * 5000 + "</html>"
    with pytest.raises(SidecarHTTPError) as ei:
        make(status(502, text=html)).health()
    assert ei.value.code is None and ei.value.status == 502 and len(str(ei.value)) < 200


def test_health_validation():
    ok = {"status": "ok", "service": "emeans-server", "backend": "cpu"}
    assert make(status(200, json=ok)).health() == ok
    with pytest.raises(SidecarHTTPError) as ei:
        make(status(200, text="<html>hi</html>")).health()
    assert "did not answer like an e-means sidecar" in str(ei.value)
    with pytest.raises(SidecarHTTPError):
        make(status(200, json={"status": "ok"})).health()


def test_key_never_in_messages():
    cases = [
        gaierror_handler,
        refused,
        connect_timeout,
        read_timeout,
        status(401),
        status(403, headers={"Server": "squid"}),
        status(302, headers={"location": "http://x/"}),
        status(500, text=KEY),
        status(200, text=KEY),
    ]
    for h in cases:
        with pytest.raises(SidecarError) as ei:
            make(h).health()
        assert KEY not in str(ei.value)


def test_key_is_stripped_before_the_header():
    from tests.fakes import make_sidecar_handler

    seen = []
    handler = make_sidecar_handler(KEY, requests=seen)
    EmeansClient(URL, f" {KEY}\n", transport=httpx.MockTransport(handler)).health()
    assert [r.headers["authorization"] for r in seen] == [f"Bearer {KEY}"]


def test_blank_or_non_ascii_key_fails_as_a_key_error():
    # Before WR-04 these surfaced as "Connection failed" or a raw UnicodeEncodeError.
    with pytest.raises(SidecarAuthError) as ei:
        EmeansClient(URL, "   \n")
    assert str(ei.value).startswith("API key is required")
    with pytest.raises(SidecarAuthError) as ei:
        EmeansClient(URL, "s3cret-é")
    assert str(ei.value).startswith("API key is invalid")
    assert "é" not in str(ei.value) and "s3cret" not in str(ei.value)


def _cluster_body(**kw):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"labels": [0, 0], "similarities": [1.0, 1.0]})

    make(handler).cluster(pack_f32([[1.0, 0.0], [0.0, 1.0]]), **kw)
    return seen[0]


def test_cluster_sends_explicit_zero_unused_threshold():
    body = _cluster_body(k=3, unused_threshold=0.0)
    assert body["unused_threshold"] == 0.0 and body["k"] == 3


def test_cluster_omits_unused_threshold_when_not_given():
    body = _cluster_body(target_cluster_size=10)
    assert "unused_threshold" not in body


def test_parse_base_url_custom_wording_and_error_class():
    with pytest.raises(ValueError) as ei:
        parse_base_url(
            "ftp://tei", what="embedding URL", example="http://tei:80", error_cls=ValueError
        )
    assert str(ei.value).startswith("Invalid embedding URL:")
    assert "http://tei:80" in str(ei.value)


def test_parse_base_url_refuses_userinfo_and_trims_slash():
    with pytest.raises(SidecarURLError):
        parse_base_url("http://u:p@tei:80")
    assert parse_base_url("http://tei:80/v1/")[0] == "http://tei:80/v1"


def test_check_header_key():
    assert check_header_key(None) is None
    assert check_header_key("  ") is None
    assert check_header_key(" abc ") == "abc"
    with pytest.raises(SidecarAuthError) as ei:
        check_header_key("xq\x00z")
    assert "xq" not in str(ei.value)


def _diversify_body(**kw):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"indices": [0]})

    make(handler).diversify(pack_f32([[1.0, 0.0]]), pack_f32([[1.0, 0.0]]), **kw)
    return seen[0]


def test_diversify_sends_fill_only_when_not_relevance():
    assert _diversify_body(fill="round_robin")["fill"] == "round_robin"
    assert "fill" not in _diversify_body()
