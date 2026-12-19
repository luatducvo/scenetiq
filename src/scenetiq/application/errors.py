class ApplicationError(Exception): ...


class NotFoundError(ApplicationError): ...


class ConflictError(ApplicationError): ...


class InvalidRequestError(ApplicationError): ...


class UnsupportedPhotoError(ApplicationError): ...


class UnknownCaptureError(NotFoundError):
    def __init__(self) -> None:
        super().__init__("unknown Capture")


class UnknownSceneError(NotFoundError):
    def __init__(self) -> None:
        super().__init__("unknown Scene")


class UnknownJobError(NotFoundError):
    def __init__(self) -> None:
        super().__init__("unknown job")


class JobBusyError(ConflictError):
    def __init__(self) -> None:
        super().__init__("another job is running")


class MissingEmbeddingsError(ConflictError): ...


class ModelServiceError(ApplicationError): ...
