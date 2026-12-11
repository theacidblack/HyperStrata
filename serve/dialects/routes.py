"""serve/dialects/routes.py - one table of the HTTP surface, with auth named per row.

`auth` is whether the route needs the API key when one is configured.  The server reads this table for its
central check (server.py: do_GET and _post), so a new route is either listed here or falls in the documented
default, and tests/test_api_routes.py checks every row against a live server.

A path ending in * is a prefix (everything below it).  "*" as a path is every other path of that method.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    method: str
    path: str
    auth: bool
    note: str = ""


ROUTES = (
    # --- GET: open routes (the web app, health, the image file whose random name is the access)
    Route("GET", "/", False, "the web app"),
    Route("GET", "/api-monitor", False, "the monitor page (served only while the monitor is on; 404 otherwise)"),
    Route("GET", "/health", False),
    Route("GET", "/api/health", False),
    Route("GET", "/web/*", False, "the web app's own files"),
    Route("GET", "/fonts/*", False, "the web app's font"),
    Route("GET", "/v1/images/files/*", False, "the random file name is the access, as an OpenAI image URL is"),
    # --- GET: keyed routes
    Route("GET", "/metrics", True, "the JSON metrics (the Monitor tab reads them)"),
    Route("GET", "/metrics/prometheus", True, "Prometheus text format"),
    Route("GET", "/api/requests", True, "the monitor's request records (only while the monitor is on)"),
    Route("GET", "/settings", True),
    Route("GET", "/config", True, "the Settings view's keys of the run config"),
    Route("GET", "/mcp", True),
    Route("GET", "/status", True, "shows the end of the answer being written"),
    Route("GET", "/v1/models", True),
    Route("GET", "/v1/models/*", True),
    Route("HEAD", "/health", False),
    Route("HEAD", "/api/health", False),
    Route("HEAD", "/v1/models", True),
    Route("HEAD", "/v1/models/*", True),
    Route("HEAD", "/models", True),
    Route("HEAD", "/props", True),
    Route("HEAD", "/slots", True),
    Route("GET", "/models", True),
    Route("GET", "/props", True),
    Route("GET", "/slots", True),
    Route("GET", "/v1/status", True),
    Route("GET", "/api/models", True),
    Route("GET", "/api/models/current", True),
    # --- POST: every route is keyed (the body is model work or changes the server's state)
    Route("POST", "/settings", True),
    Route("POST", "/config", True),
    Route("POST", "/api/models/load", True),
    Route("POST", "/api/models/unload", True),
    Route("POST", "/unload", True),
    Route("POST", "/load", True),
    Route("POST", "/slots/*", True),
    Route("POST", "/v1/responses/*", True, "retrieve/delete/cancel/compact: nothing is stored (404)"),
    Route("POST", "/v1/load", True),
    Route("POST", "/v1/unload", True),
    Route("POST", "/v1/vram", True),
    Route("POST", "/v1/responses", True),
    Route("POST", "/v1/chat/completions", True),
    Route("POST", "/v1/messages", True),
    Route("POST", "/v1/messages/count_tokens", True),
    Route("POST", "/v1/images/generations", True),
    # --- a CORS preflight carries no credentials
    Route("OPTIONS", "*", False),
)


def auth_required(method: str, path: str) -> bool | None:
    """The table's answer for this method and path: True (key), False (open), None (not listed).

    A query string and a trailing slash are ignored, as the router ignores them.  None means the caller keeps
    its documented default: POST is keyed (it was checked before its path was known), GET is open (an unknown
    GET path answers 404, never 401).
    """
    p = (path or "").split("?")[0]
    if p != "/":
        p = p.rstrip("/")
    if p == "":
        p = "/"
    for route in ROUTES:
        if route.method != method:
            continue
        if route.path == "*":
            return route.auth
        if route.path.endswith("*"):
            if p.startswith(route.path[:-1]):
                return route.auth
        elif route.path == p:
            return route.auth
    return None
