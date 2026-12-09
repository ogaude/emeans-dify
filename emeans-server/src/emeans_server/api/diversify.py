import logging
import time
from typing import Literal

import numpy as np
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from emeans_server.core import diversify as core
from emeans_server.core.engine import engine_versions
from emeans_server.errors import ApiError
from emeans_server.wire import VectorsIn, decode_vectors

log = logging.getLogger("emeans_server")
router = APIRouter()

# select_mmr holds one n x n float32 similarity matrix, rescaled in place: about 100 MB
# at this size (tracemalloc peak 100.3 MB at n=5000, d=384).
MMR_MAX_N = 5000


class DiversifyIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    query: VectorsIn
    vectors: VectorsIn
    scores: list[float] | None = None
    top_n: int | None = Field(None, ge=0)
    method: Literal["cluster", "mmr"] = "cluster"
    k: int | None = Field(None, ge=1)
    lambda_: float = Field(0.5, ge=0, le=1, alias="lambda")
    seed: int = Field(1234, ge=0, le=2**32 - 1)
    fill: Literal["relevance", "round_robin"] = "relevance"


def _bad_query() -> ApiError:
    return ApiError(422, "bad_query", "query must have shape [1, d] with the same d as vectors")


@router.post("/diversify")
async def diversify_route(body: DiversifyIn, request: Request) -> dict:
    s = request.app.state.settings

    def work():
        t0 = time.perf_counter()
        n, d = body.vectors.shape
        q = decode_vectors(body.query, s)
        if q.shape[0] != 1:
            raise _bad_query()
        if n == 0 and d >= 1:
            if q.shape[1] != d:
                raise _bad_query()
            x = np.zeros((0, d), dtype=np.float32)
        else:
            x = decode_vectors(body.vectors, s)
            if q.shape[1] != d:
                raise _bad_query()
        scores = None
        if body.scores is not None:
            scores = np.asarray(body.scores, dtype=np.float64)
            if len(scores) != n or not np.isfinite(scores).all():
                raise ApiError(422, "bad_scores", f"scores must be {n} finite numbers")
        if body.method == "mmr" and n > MMR_MAX_N:
            raise ApiError(
                413, "too_many_vectors_for_mmr", f"n={n} exceeds {MMR_MAX_N} for method mmr"
            )
        t1 = time.perf_counter()
        res = core.diversify(
            x,
            q[0],
            scores,
            body.top_n,
            body.method,
            body.k,
            body.lambda_,
            seed=body.seed,
            fill=body.fill,
        )
        t2 = time.perf_counter()
        return n, d, res, t0, t1, t2

    async with request.app.state.heavy_lock:
        n, d, res, t0, t1, t2 = await run_in_threadpool(work)
    log.info(
        "diversify n=%d d=%d method=%s top_n=%s fill=%s", n, d, body.method, body.top_n, body.fill
    )
    ev = engine_versions(s)
    out: dict = {"selected": res.selected, "relevance": res.relevance}
    if res.labels is not None:
        out["labels"] = res.labels
    out["meta"] = {
        "method_requested": body.method,
        "method_used": res.method_used,
        "k_used": res.k_used,
        "k_requested": body.k,
        "fill_used": body.fill if res.method_used == "cluster" else None,
        "top_n": body.top_n,
        "n": n,
        "relevance_source": res.relevance_source,
        "backend": "cpu",
        "timings_ms": {"decode": round((t1 - t0) * 1000), "select": round((t2 - t1) * 1000)},
        "versions": {
            "emeans_core": ev["emeans_core"],
            "faiss": ev["faiss"],
            "numpy": ev["numpy"],
            "python": ev["python"],
        },
    }
    return out
