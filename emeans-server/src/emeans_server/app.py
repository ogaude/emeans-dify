import asyncio
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from emeans_server.api import cluster, dedup, diversify, health
from emeans_server.errors import ApiError, install_handlers
from emeans_server.limits import BodyLimitMiddleware
from emeans_server.settings import Settings

_bearer = HTTPBearer(auto_error=False)


async def require_key(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    key = request.app.state.settings.api_key or ""
    if (
        creds is None
        or creds.scheme.lower() != "bearer"
        or not secrets.compare_digest(creds.credentials.encode(), key.encode())
    ):
        raise ApiError(401, "unauthorized", "Missing or invalid API key")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="emeans-server", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    # One heavy job at a time. Waiting happens on the event loop (asyncio), so queued
    # /dedup, /cluster and /diversify requests hold no threadpool thread and no decoded arrays;
    # /livez, /health and auth stay async and never need a thread either.
    app.state.heavy_lock = asyncio.Semaphore(1)
    install_handlers(app)
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=settings.max_body_bytes)

    @app.get("/livez")
    async def livez() -> dict:
        return {"status": "alive"}

    deps = [] if settings.auth_disabled else [Depends(require_key)]
    app.include_router(health.router, dependencies=deps)
    app.include_router(dedup.router, dependencies=deps)
    app.include_router(cluster.router, dependencies=deps)
    app.include_router(diversify.router, dependencies=deps)
    return app
