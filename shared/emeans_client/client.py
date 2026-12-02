"""HTTP client for the e-means sidecar. No Dify imports; errors never carry the API key."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

from .packing import PackedVectors

DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=5.0)
_MAX_ENVELOPE_MESSAGE = 200


class SidecarError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class SidecarAuthError(SidecarError):
    pass


class SidecarHTTPError(SidecarError):
    def __init__(self, message: str, status: int, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


class SidecarConnectionError(SidecarError):
    pass


class SidecarDNSError(SidecarConnectionError):
    pass


class SidecarTimeoutError(SidecarError):
    pass


class SidecarURLError(SidecarError):
    pass


class SidecarProxyError(SidecarError):
    pass


class SidecarRedirectError(SidecarError):
    pass


def _format_origin(scheme: str, host: str, port: int | None) -> str:
    if ":" in host:
        host = f"[{host}]"
    return f"{scheme}://{host}{f':{port}' if port else ''}"


def parse_base_url(
    base_url: str,
    *,
    what: str = "sidecar URL",
    example: str = "http://emeans-server:8000",
    error_cls: type[Exception] = SidecarURLError,
) -> tuple[str, str, str]:
    """Validate an admin-entered URL; return (base without trailing slash, origin, host)."""
    raw = (base_url or "").strip()
    try:
        parts = urlsplit(raw)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise error_cls(f"Invalid {what}: it could not be parsed.") from None
    if parts.scheme not in ("http", "https"):
        raise error_cls(
            f"Invalid {what}: it must start with http:// or https://, for example {example}."
        )
    if not host:
        raise error_cls(f"Invalid {what}: the host is missing.")
    if parts.username is not None or parts.password is not None:
        raise error_cls(f"Invalid {what}: user:password@ is not allowed in the URL.")
    if parts.fragment or parts.query:
        raise error_cls(f"Invalid {what}: remove the query string or #fragment.")
    origin = _format_origin(parts.scheme, host, port)
    base = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"
    try:
        # httpx rejects what urlsplit accepts (control characters, invalid IDNA hosts); fail
        # here with error_cls instead of a raw httpx.InvalidURL when the client is built.
        httpx.URL(base)
    except httpx.InvalidURL:
        raise error_cls(f"Invalid {what}: it contains characters that are not allowed.") from None
    return base, origin, host


def check_header_key(
    api_key: str | None,
    *,
    what: str = "API key",
    error_cls: type[Exception] = SidecarAuthError,
) -> str | None:
    """Strip copy-paste whitespace; None when empty; refuse keys unfit for an HTTP header.

    The messages never include any part of the key (not even a character or position).
    """
    key = (api_key or "").strip()
    if not key:
        return None
    if not all(" " <= c <= "~" for c in key):
        raise error_cls(f"{what} is invalid: it must be printable ASCII.")
    return key


def _normalize_key(api_key: str) -> str:
    """Required-key variant for the sidecar; messages never include any part of the key."""
    if not (api_key or "").strip():
        raise SidecarAuthError(
            "API key is required: use the value of EMEANS_API_KEY on the sidecar."
        )
    try:
        key = check_header_key(api_key)
    except SidecarAuthError:
        raise SidecarAuthError(
            "API key is invalid: it must be printable ASCII. Use the exact value of "
            "EMEANS_API_KEY on the sidecar."
        ) from None
    assert key is not None
    return key


def _has_gaierror(exc: BaseException) -> bool:
    seen: BaseException | None = exc
    for _ in range(10):
        seen = seen.__cause__ or seen.__context__ if seen else None
        if seen is None:
            return False
        if isinstance(seen, socket.gaierror):
            return True
    return False


class EmeansClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        base, self._origin, self._host = parse_base_url(base_url)
        api_key = _normalize_key(api_key)
        self._timeout = timeout or DEFAULT_TIMEOUT
        self._client = httpx.Client(
            base_url=base,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self._timeout,
            follow_redirects=False,
            trust_env=True,
            transport=transport,
        )

    def close(self) -> None:
        """Release the connection pool; safe to call more than once."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @classmethod
    def from_credentials(cls, credentials: Mapping[str, Any], **kw: Any) -> EmeansClient:
        return cls(
            str(credentials.get("sidecar_url") or ""), str(credentials.get("api_key") or ""), **kw
        )

    def _request(self, method: str, path: str, **kw: Any) -> dict:
        try:
            resp = self._client.request(method, path, **kw)
        except httpx.ConnectTimeout:
            raise SidecarTimeoutError(
                f"Timeout: could not connect to {self._origin} within the connect timeout "
                f"{self._timeout.connect:g} s."
            ) from None
        except httpx.ConnectError as exc:
            if _has_gaierror(exc):
                raise SidecarDNSError(
                    f"DNS failure: cannot resolve host '{self._host}'. Use the Docker service "
                    "name of the sidecar (for example http://emeans-server:8000) and attach it "
                    "to Dify's Docker network."
                ) from None
            raise SidecarConnectionError(
                f"Connection failed: cannot reach {self._origin}. Check the sidecar is running, "
                "the port is right and it is on Dify's Docker network."
            ) from None
        except httpx.TimeoutException:
            raise SidecarTimeoutError(
                f"Timeout: {self._origin} gave no response within {self._timeout.read:g} s."
            ) from None
        except httpx.HTTPError as exc:
            raise SidecarConnectionError(
                f"Connection failed: request to {self._origin} failed ({type(exc).__name__})."
            ) from None
        status = resp.status_code
        if 300 <= status < 400:
            raise SidecarRedirectError(
                f"Redirect refused: the sidecar URL answered HTTP {status}; redirects are not "
                "followed. Enter the final URL of the sidecar."
            )
        if status == 401:
            raise SidecarAuthError(
                "API key rejected by the e-means sidecar (401). "
                "Check the API key matches EMEANS_API_KEY."
            )
        if status == 403 and (
            "squid" in resp.headers.get("server", "").lower() or "x-squid-error" in resp.headers
        ):
            raise SidecarProxyError(
                "Proxy blocked the request (403 from the SSRF proxy). Set NO_PROXY=emeans-server "
                "for the plugin daemon, or allow private IPs in the SSRF proxy "
                "(SSRF_PROXY_ALLOW_PRIVATE_IPS)."
            )
        if status >= 400:
            code, detail = None, ""
            try:
                err = resp.json().get("error", {})
                code = err.get("code")
                detail = str(err.get("message", ""))[:_MAX_ENVELOPE_MESSAGE]
            except (ValueError, AttributeError):
                code, detail = None, ""
            raise SidecarHTTPError(
                f"Sidecar error: HTTP {status} ({code}): {detail}", status=status, code=code
            )
        try:
            return resp.json()
        except ValueError:
            raise SidecarHTTPError(
                f"Sidecar error: {self._origin} did not answer like an e-means sidecar",
                status=status,
            ) from None

    def health(self) -> dict:
        data = self._request("GET", "/health")
        if (
            not isinstance(data, dict)
            or data.get("status") != "ok"
            or data.get("service") != "emeans-server"
        ):
            raise SidecarHTTPError(
                f"Sidecar error: {self._origin} did not answer like an e-means sidecar",
                status=200,
            )
        return data

    def dedup(self, vectors: PackedVectors, threshold: float, method: str = "auto") -> dict:
        return self._request(
            "POST",
            "/dedup",
            json={"vectors": vectors.to_wire(), "threshold": threshold, "method": method},
        )

    def cluster(
        self,
        vectors: PackedVectors,
        *,
        k: int | None = None,
        target_cluster_size: int | None = None,
        unused_threshold: float | None = None,
    ) -> dict:
        if (k is None) == (target_cluster_size is None):
            raise ValueError("Set exactly one of k or target_cluster_size.")
        body: dict = {"vectors": vectors.to_wire()}
        if k is not None:
            body["k"] = k
        else:
            body["target_cluster_size"] = target_cluster_size
        if unused_threshold is not None:
            body["unused_threshold"] = float(unused_threshold)
        return self._request("POST", "/cluster", json=body)

    def diversify(
        self,
        query: PackedVectors,
        vectors: PackedVectors,
        *,
        scores: list[float] | None = None,
        top_n: int | None = None,
        method: str = "cluster",
        k: int | None = None,
        lambda_: float = 0.5,
        fill: str = "relevance",
    ) -> dict:
        body = {
            "query": query.to_wire(),
            "vectors": vectors.to_wire(),
            "scores": scores,
            "top_n": top_n,
            "method": method,
            "k": k,
            "lambda": lambda_,
        }
        if fill != "relevance":
            body["fill"] = fill
        return self._request("POST", "/diversify", json=body)
