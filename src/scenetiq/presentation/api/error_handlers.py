from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from loguru import logger

from scenetiq.application.errors import (
    ApplicationError,
    ConflictError,
    InvalidRequestError,
    ModelServiceError,
    NotFoundError,
    UnsupportedPhotoError,
)

_STATUS_CODES: dict[type[ApplicationError], int] = {
    NotFoundError: status.HTTP_404_NOT_FOUND,
    ConflictError: status.HTTP_409_CONFLICT,
    UnsupportedPhotoError: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    InvalidRequestError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ModelServiceError: status.HTTP_503_SERVICE_UNAVAILABLE,
}


def add_error_handlers(app: FastAPI) -> None:
    for error, code in _STATUS_CODES.items():
        app.add_exception_handler(error, _handler(code))


def _handler(code: int):
    async def reply(request: Request, exc: Exception) -> JSONResponse:
        if code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
            logger.error("Request failed: {}", exc)
        return JSONResponse({"detail": str(exc)}, status_code=code)

    return reply
