import pytest

from emeans_diversity_lib.config import ConfigError, parse_config
from tests.conftest import creds


def test_defaults():
    cfg = parse_config(creds())
    assert cfg.method == "cluster" and cfg.lambda_ == 0.5 and cfg.cluster_count is None
    assert cfg.fill == "relevance" and cfg.timeout == 10.0 and cfg.max_candidates == 100
    assert cfg.query_prefix == "" and cfg.embedding_api_key is None


@pytest.mark.parametrize(
    "field,raw,attr,expected",
    [
        ("timeout", "abc", "timeout", 10.0),
        ("timeout", "-3", "timeout", 1.0),
        ("timeout", "1e9", "timeout", 60.0),
        ("max_candidates", "abc", "max_candidates", 100),
        ("max_candidates", "-3", "max_candidates", 1),
        ("max_candidates", "1e9", "max_candidates", 1000),
        ("lambda", "7", "lambda_", 1.0),
        ("lambda", "x", "lambda_", 0.5),
        ("method", "kmeans", "method", "cluster"),
        ("fill", "zzz", "fill", "relevance"),
        ("embedding_protocol", "grpc", "embedding_protocol", "openai"),
    ],
)
def test_clamps_and_fallbacks(field, raw, attr, expected):
    cfg = parse_config(creds(embedding_model="m", **{field: raw}))
    assert getattr(cfg, attr) == expected


def test_bad_urls():
    with pytest.raises(ConfigError, match="Invalid sidecar URL:"):
        parse_config(creds(sidecar_url="ftp://x"))
    with pytest.raises(ConfigError, match="Invalid embedding URL:"):
        parse_config(creds(embedding_url="ftp://x"))


def test_openai_needs_model():
    with pytest.raises(ConfigError):
        parse_config(creds(embedding_protocol="openai"))


def test_keys_not_echoed():
    with pytest.raises(ConfigError) as exc:
        parse_config(creds(embedding_api_key="badékey-xyz"))
    assert "xyz" not in str(exc.value)
