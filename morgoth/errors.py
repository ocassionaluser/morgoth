"""Error codes returned to clients (HTTP 422 unless noted)."""


class ServiceError(Exception):
    """An error that maps to a JSON error response for one request."""

    status = 422

    def __init__(self, code: str, detail: str, status: int | None = None):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        if status is not None:
            self.status = status


IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
DECODE_FAILED = "DECODE_FAILED"
UNSUPPORTED_MODEL = "UNSUPPORTED_MODEL"
TIMEOUT = "TIMEOUT"
WORKER_CRASHED = "WORKER_CRASHED"
INTERNAL_ERROR = "INTERNAL_ERROR"
OVERLOADED = "OVERLOADED"        # HTTP 503 + Retry-After
NOT_READY = "NOT_READY"          # HTTP 503 + Retry-After
