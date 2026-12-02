"""X11: the offscreen self-test, one PASS/FAIL line per check.

No engine, no server, and always a temporary LAB_HOME.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import selfcheck  # noqa: E402

_RUN_TOKEN = uuid.uuid4().hex


def _run_self_test() -> subprocess.CompletedProcess[str]:
    """Run the whole ``--self-test`` once, with every check line captured.

    stdin and stderr are redirected as well as stdout: a Windows child that
    gets two pipes can exit with -1 and no output, which hides the check lines.
    """
    home = tempfile.mkdtemp(prefix="selftest-cli-")
    try:
        return subprocess.run(
            [sys.executable, "-m", "hyperlab", "--self-test"],
            cwd=str(NEWLAB_DIR),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
            env={**os.environ, "LAB_HOME": home},
        )
    finally:
        shutil.rmtree(home, ignore_errors=True)


def _shared_slot():
    """A result file and a lock, shared by every pytest worker in this run."""
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID") or f"local-{_RUN_TOKEN}"
    base = Path(tempfile.gettempdir()) / f"hyperlab-selfcheck-{run_id}"
    return base.with_suffix(".json"), base.with_suffix(".lock")


@pytest.fixture(scope="session")
def full_self_test() -> subprocess.CompletedProcess[str]:
    """One whole ``--self-test`` run, shared by both tree tests.

    With pytest-xdist the two tests can land on different workers, so the
    result lives in a temp file for the run and one worker holds the lock.
    """
    result_path, lock_path = _shared_slot()
    deadline = time.monotonic() + 600
    while True:
        try:
            os.close(os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if result_path.is_file():
                break
            if time.monotonic() > deadline:
                try:
                    os.unlink(lock_path)
                except OSError:
                    pass
                continue
            time.sleep(0.1)
    try:
        if result_path.is_file():
            data = json.loads(result_path.read_text(encoding="utf-8"))
            return subprocess.CompletedProcess(
                args=[], returncode=int(data["returncode"]), stdout=str(data["stdout"])
            )
        result = _run_self_test()
        result_path.write_text(
            json.dumps({"returncode": result.returncode, "stdout": result.stdout}),
            encoding="utf-8",
        )
        return result
    finally:
        try:
            os.unlink(lock_path)
        except OSError:
            pass


@pytest.mark.slow
def test_every_section_passes_on_the_real_tree(
    full_self_test: subprocess.CompletedProcess[str],
) -> None:
    result = full_self_test
    output = result.stdout[-2000:]
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    checks = [line for line in lines if line.startswith(("PASS ", "FAIL "))]
    assert checks, output
    seen = {line[5:].split(":", 1)[0] for line in checks}
    assert {name for name, _ in selfcheck.SECTIONS} <= seen, (seen, output)
    failed = [line for line in checks if line.startswith("FAIL ")]
    assert not failed, (failed, output)
    assert result.returncode == 0, output
    assert lines[-1] == f"self-test: {len(checks)} passed, 0 failed, {len(checks)} checks"


def test_a_failing_check_prints_fail_and_returns_one(monkeypatch) -> None:
    lines: list[str] = []

    def broken() -> list[selfcheck.Check]:
        return [
            selfcheck.check("demo: this passes", True),
            selfcheck.check("demo: this fails", False, "because"),
        ]

    monkeypatch.setattr(
        selfcheck, "SECTIONS", (("demo", broken),)
    )
    code = selfcheck.run(out=lines.append)
    assert code == 1
    assert lines[0].startswith("PASS demo: this passes")
    assert lines[1].startswith("FAIL demo: this fails")
    assert "because" in lines[1]
    assert lines[-1] == "self-test: 1 passed, 1 failed, 2 checks"


def test_a_raising_section_is_a_fail_line(monkeypatch) -> None:
    lines: list[str] = []

    def explodes() -> list[selfcheck.Check]:
        raise RuntimeError("boom")

    monkeypatch.setattr(selfcheck, "SECTIONS", (("demo", explodes),))
    code = selfcheck.run(out=lines.append)
    assert code == 1
    assert lines[0].startswith("FAIL demo: the section ran")
    assert "boom" in lines[0]
    assert lines[-1].endswith("0 passed, 1 failed, 1 checks")


def test_the_self_test_uses_a_temp_lab_home(monkeypatch) -> None:
    seen: list[str] = []
    temp = tempfile.mkdtemp(prefix="selftest-home-")
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: temp)

    def reads_home() -> list[selfcheck.Check]:
        import os

        seen.append(os.environ.get("LAB_HOME", ""))
        return [selfcheck.check("demo: home", True)]

    monkeypatch.setattr(selfcheck, "SECTIONS", (("demo", reads_home),))
    code = selfcheck.run(out=lambda line: None)
    assert code == 0
    assert seen == [temp]


def test_vision_and_draft_check_the_family_gates() -> None:
    vision = {item.name: item.ok for item in selfcheck.section_vision()}
    assert vision["vision: qwen35moe takes a projector"]
    assert vision["vision: flint is text only"]
    draft = {item.name: item.ok for item in selfcheck.section_draft()}
    assert draft["draft: Qwen3.6 runs its MTP block and a file"]
    assert draft["draft: Flint runs no drafter"]
    assert draft["draft: Flint says why in one sentence"]


@pytest.mark.slow
def test_the_cli_prints_a_pass_line_per_check_and_exits_zero(
    full_self_test: subprocess.CompletedProcess[str],
) -> None:
    result = full_self_test
    assert result.returncode == 0, result.stdout[-2000:]
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert any(line.startswith("PASS ") for line in lines)
    assert not any(line.startswith("FAIL ") for line in lines)
    assert lines[-1].startswith("self-test: ")
    assert " 0 failed" in lines[-1]


def test_check_flag_is_unchanged() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "hyperlab", "--check"],
        cwd=str(NEWLAB_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert "Build" in result.stdout.split()
    assert "self-test" not in result.stdout
