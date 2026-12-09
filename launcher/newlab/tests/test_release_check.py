"""Release check: version compare, failure mapping, and no network at import.

Every test injects its own ``fetch``; nothing here touches the network.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import release_check  # noqa: E402

MODULE_PATH = Path(release_check.__file__)


def payload(tag: str, *, asset: str = "hyper-0.2.1-cu13.zip") -> dict:
    return {
        "tag_name": tag,
        "body": "notes",
        "published_at": "2026-12-09T00:00:00Z",
        "assets": [
            {
                "name": asset,
                "browser_download_url": f"https://example.invalid/{asset}",
            }
        ],
    }


def fetch_returning(body: dict, status: int = 200):
    def fetch(url: str) -> tuple[int, str]:
        return status, json.dumps(body)

    return fetch


def test_a_higher_release_is_newer() -> None:
    result = release_check.check("0.2.0", fetch_returning(payload("v0.2.1")))
    assert result.state == "newer"
    assert result.release is not None
    assert result.release.version == "0.2.1"
    assert result.current_version == "0.2.0"


def test_an_equal_release_is_current() -> None:
    result = release_check.check("0.2.0", fetch_returning(payload("0.2.0")))
    assert result.state == "current"
    assert "up to date" in result.message


def test_a_lower_release_is_current_and_never_offered() -> None:
    result = release_check.check("0.2.0", fetch_returning(payload("v0.1.9")))
    assert result.state == "current"
    assert "up to date" in result.message
    assert "download" not in result.message


def test_the_compare_is_numeric_not_lexical() -> None:
    result = release_check.check("0.9.0", fetch_returning(payload("v0.10.0")))
    assert result.state == "newer"
    assert result.release is not None
    assert result.release.version == "0.10.0"


def test_a_404_is_unavailable_with_a_reason() -> None:
    result = release_check.check("0.2.0", lambda url: (404, ""))
    assert result.state == "unavailable"
    assert "404" in result.message
    assert result.release is None


def test_a_403_is_unavailable_with_a_reason() -> None:
    result = release_check.check("0.2.0", lambda url: (403, ""))
    assert result.state == "unavailable"
    assert "403" in result.message


def test_an_answer_that_is_not_a_release_is_unavailable() -> None:
    body = {"message": "Not Found"}
    result = release_check.check("0.2.0", fetch_returning(body))
    assert result.state == "unavailable"
    assert "not a release" in result.message


def test_a_network_error_is_unavailable_not_a_raise() -> None:
    def broken(url: str) -> tuple[int, str]:
        raise OSError("no route to host")

    result = release_check.check("0.2.0", broken)
    assert result.state == "unavailable"
    assert "no route to host" in result.message


def test_the_tag_parses_with_and_without_a_leading_v() -> None:
    with_v = release_check.parse_release(payload("v0.2.1"))
    without_v = release_check.parse_release(payload("0.2.1"))
    assert with_v is not None and without_v is not None
    assert with_v.version == without_v.version == "0.2.1"
    assert with_v == without_v


def test_nothing_runs_at_import_and_the_repository_has_one_home() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # urlopen may only appear inside a function body, never at module level.
    for line in source.splitlines():
        if "urlopen" in line:
            assert line[:1].isspace(), line

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "urlopen"
    ]
    assert calls, "the default fetch should use urlopen"
    function_nodes = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        for child in ast.walk(node)
    }
    assert all(id(call) in function_nodes for call in calls)

    # No call may run while the module is imported.
    inside_a_definition = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for child in ast.walk(node)
    }
    top_level_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and id(node) not in inside_a_definition
    ]
    assert top_level_calls == []

    # Exactly one module constant holds the repository URL.
    repository_constants = []
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            if "github.com" in value.value:
                repository_constants.append(value.value)
    assert len(repository_constants) == 1, repository_constants
    assert release_check.REPOSITORY_API == repository_constants[0]
