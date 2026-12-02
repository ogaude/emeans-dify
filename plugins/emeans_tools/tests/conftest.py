import pytest

from tests.fakes import StubSession, make_mock_transport, make_sidecar_handler


@pytest.fixture
def stub_session() -> StubSession:
    return StubSession()


@pytest.fixture
def sidecar_requests() -> list:
    return []


@pytest.fixture
def mock_transport(sidecar_requests):
    return make_mock_transport(make_sidecar_handler("k", sidecar_requests))
