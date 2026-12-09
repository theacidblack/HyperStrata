"""serve/dialects/errors.py - one error body per dialect, in that dialect's own shape.

  OpenAI     {"error": {"type", "message", "code"}}
  Anthropic  {"type": "error", "error": {"type", "message"}}
  Responses  {"error": {"message", "type", "param", "code"}}

`type` is the dialect's word for the status, `code` an OpenAI/Responses machine code (the Anthropic shape has
no code field).  The helpers only shape a body; the route still chooses the status and the message.
"""
from __future__ import annotations

# Anthropic's error types for an HTTP status (its API reference).  A status not named here is a request error
# below 500 and a server error above it.
ANTHROPIC_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    408: "invalid_request_error",
    409: "api_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "overloaded_error",
    529: "overloaded_error",
}


def api_of(path: str) -> str:
    """The dialect a request path speaks: "anthropic", "responses" or (the default) "openai"."""
    p = (path or "").split("?")[0].rstrip("/")
    if p in ("/v1/messages", "/v1/messages/count_tokens"):
        return "anthropic"
    if p == "/v1/responses" or p.startswith("/v1/responses/"):
        return "responses"
    return "openai"


def openai_error_body(message: str, kind: str = "invalid_request_error", code: str | None = None) -> dict:
    err = {"type": kind, "message": message}
    if code is not None:
        err["code"] = code
    return {"error": err}


def anthropic_error_body(message: str, status: int = 400, kind: str | None = None) -> dict:
    if kind is None:
        kind = ANTHROPIC_ERROR_TYPES.get(status) or ("api_error" if status >= 500 else "invalid_request_error")
    return {"type": "error", "error": {"type": kind, "message": message}}


def responses_error_body(message: str, kind: str = "invalid_request_error", code: str | None = None,
                         param: str | None = None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def error_body(api: str, status: int, message: str, kind: str | None = None, code: str | None = None,
               param: str | None = None) -> dict:
    """The body a dialect sends for an HTTP error status.

    `kind` names a type the caller knows better than the status does (OpenAI's "model_busy" for a 409,
    "structured_output_failed" for a 502); the default follows the status.
    """
    if api == "anthropic":
        return anthropic_error_body(message, status, kind)
    if api == "responses":
        if kind is None:
            kind = "server_error" if status >= 500 else "invalid_request_error"
        return responses_error_body(message, kind, code, param)
    if kind is None:
        kind = "server_error" if status >= 500 else "invalid_request_error"
    return openai_error_body(message, kind, code)
