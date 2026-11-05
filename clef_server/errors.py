"""Error types shared by REST and WebSocket layers."""

from __future__ import annotations


class ClefError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class InputError(ClefError):
    status_code = 400
    code = "invalid_request"


class NotReadyError(ClefError):
    status_code = 503
    code = "model_not_ready"


class QueueFullError(ClefError):
    status_code = 429
    code = "queue_full"


class TooLargeError(ClefError):
    status_code = 413
    code = "request_too_large"
