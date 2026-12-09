"""Repository update: inspect a clone, fast-forward a pull, read binary defaults.

The owner's third update path: the user cloned the repository, so an update is
``git pull`` followed by a rebuild.  Nothing here runs on its own.  There is no
auto check, no polling and no network call until the caller asks for one.

Every git command goes through an injectable runner, a callable that takes an
argv list and returns ``(returncode, stdout, stderr)``.  Tests pass a fake, so
no test touches a real repository.  The default runner wraps ``subprocess.run``
with a timeout.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

GIT_TIMEOUT_S = 30

# A runner takes an argv list and returns (returncode, stdout, stderr).
Runner = Callable[[list[str]], tuple[int, str, str]]
Outcome = tuple[int, str, str]


class RepoError(Exception):
    """One refusal, phrased as a sentence a screen can print."""


@dataclass(frozen=True)
class RepoState:
    """What a clone looks like right now; safe to show without touching it."""

    path: Path
    is_repo: bool
    branch: str
    head: str
    dirty: bool
    behind: int | None
    reason: str


@dataclass(frozen=True)
class PullResult:
    """The heads around a fast-forward pull and how many commits arrived."""

    old_head: str
    new_head: str
    commits: int
    output: str

    def message(self) -> str:
        """One line for a screen: the move, or that nothing arrived."""
        if self.commits == 0:
            return "the clone is already up to date"
        return (
            f"pulled {self.commits} commit"
            f"{'' if self.commits == 1 else 's'}: "
            f"{_short(self.old_head)} -> {_short(self.new_head)}"
        )


class Defaults(dict[str, str]):
    """A parsed ``name=value`` table with a ``reason`` when it came back empty."""

    def __init__(
        self, values: dict[str, str] | None = None, reason: str = ""
    ) -> None:
        super().__init__(values or {})
        self.reason = reason


def _default_runner(argv: list[str]) -> Outcome:
    """Run one command with a timeout and never raise for a missing program."""
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (1, "", str(exc))
    return (int(done.returncode), done.stdout or "", done.stderr or "")


def _git(path: Path, args: Iterable[str], run: Runner) -> Outcome:
    """Run one git command against ``path`` and normalise its result."""
    argv = ["git", "-C", str(path), *args]
    try:
        code, out, err = run(argv)
    except OSError as exc:
        return (1, "", str(exc))
    return (int(code), str(out or ""), str(err or ""))


def _line(path: Path, args: Iterable[str], run: Runner) -> str:
    """The first trimmed stdout line of a git command, or an empty string."""
    code, out, _err = _git(path, args, run)
    if code != 0:
        return ""
    return out.strip()


def _short(sha: str) -> str:
    text = (sha or "").strip()
    return text[:12] if text else "unknown"


def _upstream(path: Path, run: Runner) -> str:
    """The upstream branch of the current branch, or an empty string."""
    return _line(
        path,
        ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
        run,
    )


def inspect_repo(path: object, run: Runner | None = None) -> RepoState:
    """Read the clone at ``path``: branch, head, dirt and commits behind.

    A path that is not a git work tree is reported, not raised: the screen needs
    to show why the update path is unavailable.
    """
    runner = run or _default_runner
    root = Path(str(path))
    code, out, err = _git(
        root, ["rev-parse", "--is-inside-work-tree"], runner
    )
    if code != 0 or out.strip().lower() != "true":
        why = err.strip() or "git says this is not a work tree"
        return RepoState(
            path=root,
            is_repo=False,
            branch="",
            head="",
            dirty=False,
            behind=None,
            reason=f"{root} is not a git repository; {why}",
        )

    branch = _line(root, ["rev-parse", "--abbrev-ref", "HEAD"], runner)
    head = _line(root, ["rev-parse", "HEAD"], runner)
    status_code, status_out, _status_err = _git(
        root, ["status", "--porcelain"], runner
    )
    dirty = status_code == 0 and bool(status_out.strip())

    behind: int | None = None
    if _upstream(root, runner):
        count = _line(root, ["rev-list", "--count", "HEAD..@{u}"], runner)
        if count.isdigit():
            behind = int(count)

    return RepoState(
        path=root,
        is_repo=True,
        branch=branch,
        head=head,
        dirty=dirty,
        behind=behind,
        reason="",
    )


def pull(path: object, run: Runner | None = None) -> PullResult:
    """Fast-forward the clone at ``path`` onto its upstream.

    Refuses, with a named error saying what to do, when the tree is not a
    repository, when it has uncommitted changes, or when the branch has no
    upstream.  Only ``git pull --ff-only`` is ever issued.
    """
    runner = run or _default_runner
    state = inspect_repo(path, runner)

    if not state.is_repo:
        raise RepoError(
            f"{state.path} is not a git repository; update needs a clone "
            "that can be pulled"
        )
    if state.dirty:
        raise RepoError(
            "the clone has uncommitted changes; commit or stash them before "
            "updating"
        )
    if not state.branch or state.branch == "HEAD":
        raise RepoError(
            "the clone is not on a branch; switch to a branch before updating"
        )
    if not _upstream(state.path, runner):
        raise RepoError(
            f"branch {state.branch} has no upstream; set one with "
            f"git branch --set-upstream-to=<remote>/{state.branch} before "
            "updating"
        )

    old_head = state.head
    code, out, err = _git(state.path, ["pull", "--ff-only"], runner)
    if code != 0:
        detail = (err.strip() or out.strip() or "git returned no message")
        raise RepoError(f"git pull --ff-only failed: {detail[:240]}")

    new_head = _line(state.path, ["rev-parse", "HEAD"], runner)
    commits = _commits_between(state.path, old_head, new_head, runner)
    return PullResult(
        old_head=old_head,
        new_head=new_head,
        commits=commits,
        output=out,
    )


def _commits_between(
    path: Path, old_head: str, new_head: str, run: Runner
) -> int:
    """How many commits the pull brought in; a missing answer is zero."""
    if not old_head or not new_head or old_head == new_head:
        return 0
    count = _line(
        path, ["rev-list", "--count", f"{old_head}..{new_head}"], run
    )
    return int(count) if count.isdigit() else 0


def defaults_from_binary(
    exe_path: object, run: Runner | None = None
) -> Defaults:
    """Read ``<exe> --defaults`` into a ``name=value`` table.

    An old binary that does not know the flag is not a failure: the result is
    empty and its ``reason`` says so, so the caller keeps its own defaults.
    """
    runner = run or _default_runner
    exe = Path(str(exe_path))
    argv = [str(exe), "--defaults"]
    try:
        code, out, err = runner(argv)
    except OSError as exc:
        return Defaults({}, f"{exe.name} could not be run: {exc}")
    code = int(code)
    if code != 0:
        detail = str(err or out or "").strip()
        reason = (
            f"{exe.name} does not know --defaults; using the lab's own table"
        )
        if detail:
            reason += f" ({detail[:120]})"
        return Defaults({}, reason)

    values: dict[str, str] = {}
    for raw in str(out or "").splitlines():
        line = raw.strip()
        if not line or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if not name:
            continue
        values[name] = value.strip()
    if not values:
        return Defaults(
            {},
            f"{exe.name} printed no name=value defaults; using the lab's table",
        )
    return Defaults(values)


__all__ = [
    "Defaults",
    "GIT_TIMEOUT_S",
    "PullResult",
    "RepoError",
    "RepoState",
    "defaults_from_binary",
    "inspect_repo",
    "pull",
]
