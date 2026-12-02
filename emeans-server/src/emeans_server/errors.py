import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

log = logging.getLogger("emeans_server")

_HTTP_CODES = {
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, index: int | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.index = index


def envelope(code: str, message: str, index: int | None = None) -> dict:
    err: dict = {"code": code, "message": message}
    if index is not None:
        err["index"] = index
    return {"error": err}


def install_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else None
        return JSONResponse(
            envelope(exc.code, exc.message, exc.index), status_code=exc.status, headers=headers
        )

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException):
        code = _HTTP_CODES.get(exc.status_code, "http_error")
        headers = dict(exc.headers or {})
        if exc.status_code == 401:
            headers.setdefault("WWW-Authenticate", "Bearer")
        return JSONResponse(
            envelope(code, str(exc.detail)), status_code=exc.status_code, headers=headers or None
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        errs = exc.errors()
        if errs:
            loc = ".".join(str(p) for p in errs[0].get("loc", ()) if p != "body")
            message = f"{loc}: {errs[0].get('msg', 'invalid value')}"
        else:
            message = "invalid request"
        return JSONResponse(envelope("invalid_request", message), status_code=422)

    @app.exception_handler(Exception)
    async def _internal_error(_: Request, exc: Exception):
        # Keep the JSON envelope for anything unexpected; the message names only the
        # exception type, never its text (which could carry request data).
        log.exception("unhandled error")
        return JSONResponse(
            envelope("internal_error", f"Internal server error ({type(exc).__name__})"),
            status_code=500,
        )
