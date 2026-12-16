from __future__ import annotations

class ACSVException(Exception):
    def __init__(self, message, retry=False, retry_with_new_strategy=False):
        super().__init__(message)
        self._message = message
        self._retry = retry
        self._retry_with_new_strategy = retry_with_new_strategy

    def __str__(self):
        return self._message

    @property
    def retry(self):
        return self._retry

    @property
    def retry_with_new_strategy(self):
        return self._retry_with_new_strategy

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