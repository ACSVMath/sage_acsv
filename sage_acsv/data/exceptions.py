from __future__ import annotations

class ACSVException(Exception):
    def __init__(self, message, retry=False):
        super().__init__(message)
        self._message = message
        self._retry = retry

    def __str__(self):
        return self._message

    @property
    def retry(self):
        return self._retry

class JuliaBackendError(ACSVException):
    """Raised when the Julia backend cannot be used because juliacall, Julia,
    or a required Julia package is missing or cannot be started.
    """

class Macaulay2BackendError(ACSVException):
    """Raised when the Macaulay2 backend cannot be used due to incompatible input
    or unsupported Groebner term order.
    """

class MSolveInputError(ACSVException):
    """Raised when msolve fails to parse an input due to input size or formatting.
    """