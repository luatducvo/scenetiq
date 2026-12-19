from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from scenetiq.application.errors import (
    ApplicationError,
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    UnsupportedPhotoError,
)

_STATUS_CODES: dict[type[ApplicationError], int] = {
    NotFoundError: status.HTTP_404_NOT_FOUND,
    ConflictError: status.HTTP_409_CONFLICT,
    UnsupportedPhotoError: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    InvalidRequestError: status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def add_error_handlers(app: FastAPI) -> None:
    for error, code in _STATUS_CODES.items():
        app.add_exception_handler(error, _handler(code))


def _handler(code: int):
    async def reply(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=code)

    return reply
