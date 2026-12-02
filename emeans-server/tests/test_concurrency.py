"""WR-01: queued heavy requests must not hold threadpool threads or decoded arrays."""

import threading

import anyio.to_thread
import numpy as np
from conftest import b64
from fastapi.testclient import TestClient

from emeans_server.api import dedup as dedup_api
from emeans_server.app import create_app
from emeans_server.settings import Settings

AUTH = {"Authorization": "Bearer test-key"}
WAIT = 10


def test_livez_and_health_respond_while_heavy_work_is_queued(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    decodes = []
    real_decode = dedup_api.decode_vectors
    real_dedup = dedup_api.dedup_exact

    def counting_decode(v, s):
        decodes.append(1)
        return real_decode(v, s)

    def blocking_dedup(x, threshold, block):
        started.set()
        assert release.wait(WAIT)
        return real_dedup(x, threshold, block=block)

    monkeypatch.setattr(dedup_api, "decode_vectors", counting_decode)
    monkeypatch.setattr(dedup_api, "dedup_exact", blocking_dedup)

    app = create_app(Settings(api_key="test-key"))
    body = {"vectors": b64(np.eye(3, dtype=np.float32))}
    results: list[int] = []

    with TestClient(app) as c:

        def shrink_pool():
            anyio.to_thread.current_default_thread_limiter().total_tokens = 1

        # One threadpool thread: the running job takes it, so anything that still
        # needs a thread (sync /livez, sync auth, a waiter parked on a lock) would hang.
        c.portal.call(shrink_pool)

        def post():
            results.append(c.post("/dedup", json=body, headers=AUTH).status_code)

        first = threading.Thread(target=post)
        first.start()
        assert started.wait(WAIT)
        queued = [threading.Thread(target=post) for _ in range(3)]
        for t in queued:
            t.start()

        probes: dict[str, int] = {}

        def probe():
            probes["livez"] = c.get("/livez").status_code
            probes["health"] = c.get("/health", headers=AUTH).status_code

        p = threading.Thread(target=probe)
        p.start()
        p.join(WAIT)
        alive = p.is_alive()
        # Queued requests have not decoded anything while waiting for the lock.
        decoded_while_busy = len(decodes)
        release.set()
        for t in [first, *queued]:
            t.join(WAIT)

    assert not alive, "/livez or /health blocked behind queued heavy work"
    assert probes == {"livez": 200, "health": 200}
    assert decoded_while_busy == 1
    assert results == [200] * 4
