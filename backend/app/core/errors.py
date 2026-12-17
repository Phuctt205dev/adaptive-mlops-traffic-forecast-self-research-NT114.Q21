import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from backend.app.core.application_error import ApplicationError
from backend.app.core.logging_config import request_id_var

logger = logging.getLogger("traffic_api.errors")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApplicationError)
    async def handle_application_error(
        _request: Request,
        error: ApplicationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content={
                "error": {
                    "code": error.code,
                    "message": error.message,
                    "details": {},
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
        # Log everything with the request id; return nothing internal to the client.
        request_id = request_id_var.get() or request.headers.get("x-request-id")
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        headers = {"X-Request-ID": request_id} if request_id else None
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred. Please try again later.",
                    "details": {"request_id": request_id} if request_id else {},
                }
            },
            headers=headers,
        )
