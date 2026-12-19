from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status
from fastapi import Path as FastApiPath

from scenetiq.presentation.api.dependencies import BackendDep
from scenetiq.presentation.api.schemas import ID_PATTERN, CaptureIn, CaptureOut

router = APIRouter()


@router.post("/captures", status_code=status.HTTP_201_CREATED)
def start_capture(body: CaptureIn, backend: BackendDep) -> CaptureOut:
    return CaptureOut(capture_id=backend.start_capture.run(body.view_count))


@router.post("/captures/{capture_id}/views", status_code=status.HTTP_204_NO_CONTENT)
def add_view(
    backend: BackendDep,
    capture_id: Annotated[str, FastApiPath(pattern=ID_PATTERN)],
    index: Annotated[int, Form(ge=0)],
    image: Annotated[UploadFile, File()],
) -> None:
    backend.add_view.run(capture_id, index, image.filename or "", image.file)
