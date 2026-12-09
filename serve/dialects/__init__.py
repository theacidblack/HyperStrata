"""serve/dialects - the API dialects' shared facts: which dialect a path speaks, its error body, and the route table.

This is an extraction, not a rewrite: each function here returns exactly the body the route sent before
(see tests/test_api_errors.py and the API document dev/docs/API.md).  The dialect handlers themselves stay in
serve/server.py until a split earns its own fixture.
"""
from __future__ import annotations

from serve.dialects.errors import anthropic_error_body, api_of, error_body, openai_error_body, responses_error_body
from serve.dialects.routes import ROUTES, Route, auth_required

__all__ = ["ROUTES", "Route", "auth_required", "api_of", "error_body",
           "openai_error_body", "anthropic_error_body", "responses_error_body"]
