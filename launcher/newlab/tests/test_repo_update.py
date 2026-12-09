"""Repository update: state, refusals, the pull argv and binary defaults.

No git, no binary and no network: every command goes through a fake runner.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services.repo_update import (  # noqa: E402
    Defaults,
    RepoError,
    defaults_from_binary,
    inspect_repo,
    pull,
)


class FakeRunner:
    """Record every argv and answer from one handler; never runs a program."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        return self.handler(list(argv))

    def ran(self, *tail: str) -> bool:
        """True when a command's arguments after ``git -C <path>`` match."""
        return any(call[3:] == list(tail) for call in self.calls)


def make_git(
    *,
    is_repo: bool = True,
    branch: str = "main",
    head: str = "head0",
    status: str = "",
    upstream: str | None = "origin/main",
    behind: str = "0",
) -> tuple[FakeRunner, dict[str, str]]:
    """A fake git that answers one clean clone, with knobs for the refusals."""
    state = {"head": head}

    def handle(argv: list[str]) -> tuple[int, str, str]:
        tail = argv[3:]
        if tail == ["rev-parse", "--is-inside-work-tree"]:
            return (0, "true\n" if is_repo else "false\n", "")
        if tail == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return (0, f"{branch}\n", "")
        if tail == ["rev-parse", "HEAD"]:
            return (0, f"{state['head']}\n", "")
        if tail == ["status", "--porcelain"]:
            return (0, status, "")
        if tail == [
            "rev-parse",
            "--abbrev-ref",
            "--symbolic-full-name",
            "@{u}",
        ]:
            if upstream is None:
                return (1, "", "fatal: no upstream configured\n")
            return (0, f"{upstream}\n", "")
        if tail == ["rev-list", "--count", "HEAD..@{u}"]:
            return (0, f"{behind}\n", "")
        if tail == ["pull", "--ff-only"]:
            state["head"] = "head-new"
            return (0, "Updating head0..head-new\nFast-forward\n", "")
        if tail[:2] == ["rev-list", "--count"] and len(tail) == 3:
            return (0, "2\n", "")
        return (1, "", f"unexpected command: {' '.join(argv)}\n")

    return FakeRunner(handle), state


def test_clean_repo_with_an_upstream_three_behind(tmp_path: Path) -> None:
    runner, _state = make_git(behind="3")
    state = inspect_repo(tmp_path, runner)

    assert state.is_repo is True
    assert state.branch == "main"
    assert state.head == "head0"
    assert state.dirty is False
    assert state.behind == 3
    assert state.reason == ""


def test_dirty_repo_refuses_pull_and_runs_no_pull(tmp_path: Path) -> None:
    runner, _state = make_git(status=" M src/frame.cpp\n")
    with pytest.raises(RepoError) as caught:
        pull(tmp_path, runner)

    assert "uncommitted" in str(caught.value)
    assert runner.ran("status", "--porcelain")
    assert not runner.ran("pull", "--ff-only")


def test_no_upstream_is_refused_and_named(tmp_path: Path) -> None:
    runner, _state = make_git(upstream=None)
    with pytest.raises(RepoError) as caught:
        pull(tmp_path, runner)

    assert "upstream" in str(caught.value)
    assert "main" in str(caught.value)
    assert not runner.ran("pull", "--ff-only")


def test_not_a_repo_is_refused(tmp_path: Path) -> None:
    runner, _state = make_git(is_repo=False)

    state = inspect_repo(tmp_path, runner)
    assert state.is_repo is False
    assert "not a git repository" in state.reason

    with pytest.raises(RepoError) as caught:
        pull(tmp_path, runner)
    assert "not a git repository" in str(caught.value)
    assert not runner.ran("pull", "--ff-only")


def test_pull_issues_ff_only_and_reports_the_move(tmp_path: Path) -> None:
    runner, _state = make_git()
    result = pull(tmp_path, runner)

    assert runner.ran("pull", "--ff-only")
    assert result.old_head == "head0"
    assert result.new_head == "head-new"
    assert result.commits == 2
    assert "2 commits" in result.message()


def test_defaults_parses_name_value_lines(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake(argv: list[str]) -> tuple[int, str, str]:
        calls.append(list(argv))
        return (0, "version=0.2.0\nlane=cu13\nmax-context=131072\n", "")

    exe = tmp_path / "hyper.exe"
    parsed = defaults_from_binary(exe, fake)

    assert parsed == {
        "version": "0.2.0",
        "lane": "cu13",
        "max-context": "131072",
    }
    assert isinstance(parsed, Defaults)
    assert parsed.reason == ""
    assert calls == [[str(exe), "--defaults"]]


def test_old_binary_without_the_flag_is_empty_with_a_reason(
    tmp_path: Path,
) -> None:
    def fake(_argv: list[str]) -> tuple[int, str, str]:
        return (2, "", "unknown option --defaults\n")

    parsed = defaults_from_binary(tmp_path / "hyper.exe", fake)

    assert isinstance(parsed, Defaults)
    assert parsed == {}
    assert "--defaults" in parsed.reason


def test_binary_with_no_name_value_lines_is_empty_with_a_reason(
    tmp_path: Path,
) -> None:
    def fake(_argv: list[str]) -> tuple[int, str, str]:
        return (0, "hyper version 0.1.0\n", "")

    parsed = defaults_from_binary(tmp_path / "hyper.exe", fake)

    assert parsed == {}
    assert "name=value" in parsed.reason
