import pytest

from tests.fakes import (
    make_dispatch_transport,
    make_openai_embed_handler,
    make_sidecar_handler,
    make_tei_embed_handler,
)

SIDECAR_KEY = "s3cret-key-123"
OPENAI_KEY = "emb-key-456"


@pytest.fixture
def sidecar_requests() -> list:
    return []


@pytest.fixture
def embed_requests() -> list:
    return []


@pytest.fixture
def dispatch_transport(sidecar_requests, embed_requests):
    return make_dispatch_transport(
        {
            "emeans-server": make_sidecar_handler(SIDECAR_KEY, sidecar_requests),
            "tei": make_tei_embed_handler(embed_requests),
            "oai": make_openai_embed_handler(embed_requests, api_key=OPENAI_KEY),
        }
    )


def creds(**overrides) -> dict:
    base = {
        "sidecar_url": "http://emeans-server:8000",
        "api_key": SIDECAR_KEY,
        "embedding_protocol": "tei",
        "embedding_url": "http://tei:80",
        "method": "cluster",
    }
    base.update(overrides)
    return base


@pytest.fixture
def model(monkeypatch, dispatch_transport):
    from models.rerank import rerank as module

    monkeypatch.setattr(module, "_transport", dispatch_transport)
    return module.EmeansDiversityRerankModel(model_schemas=[])


@pytest.fixture
def log_records():
    """Collect records of the 'emeans_diversity' logger (it does not propagate to caplog)."""
    import logging

    from emeans_diversity_lib.log import get_logger

    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    logger = get_logger()
    handler = Collect(level=logging.DEBUG)
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)


def build_model(monkeypatch, **handlers):
    """Model whose HTTP goes to in-process handlers keyed by host (defaults: sidecar, tei)."""
    from models.rerank import rerank as module

    table = {
        "emeans-server": make_sidecar_handler(SIDECAR_KEY),
        "tei": make_tei_embed_handler(),
    }
    table.update(handlers)
    monkeypatch.setattr(module, "_transport", make_dispatch_transport(table))
    return module.EmeansDiversityRerankModel(model_schemas=[])
