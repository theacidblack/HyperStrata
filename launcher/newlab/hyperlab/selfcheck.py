"""``python -m hyperlab --self-test`` (X11).

Six sections, offscreen, with a temporary LAB_HOME: no engine, no server, no
network.  Every check prints one PASS or FAIL line, and the last line is the
count.  The exit code is 0 only when every check passed.

The sections are the archived lab's switches, in one place:

* ``structure``  pages, tokens, and the no-hex rule
* ``frame``      every page at 80x24, 120x36 and 160x50, no over-wide line and
                 no widget outside the screen
* ``keys``       one key map, and no digit, q or ctrl+c shadow
* ``vision``     the projector gate per family
* ``draft``      the draft gate per family
* ``loop``       the run-config round-trip
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

FRAME_SIZES: tuple[tuple[int, int], ...] = ((80, 24), (120, 36), (160, 50))
_HEX = re.compile(r"#[0-9A-Fa-f]{3,8}\b")


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""

    @property
    def line(self) -> str:
        word = "PASS" if self.ok else "FAIL"
        return f"{word} {self.name}" + (f"   {self.detail}" if self.detail and not self.ok else "")


def check(name: str, ok: bool, detail: str = "") -> Check:
    return Check(name, bool(ok), str(detail))


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def _lab_dir() -> Path:
    return Path(__file__).resolve().parent


def section_structure() -> list[Check]:
    from .app import HyperLab

    lab = _lab_dir()
    pages = lab / "pages"
    out: list[Check] = []
    keys = list(HyperLab(splash=False, onboarding=False)._pages())
    missing = [key for key in keys if not (pages / key / "page.py").is_file()]
    out.append(check("structure: every page has a page.py", not missing, ", ".join(missing)))
    no_panel = [
        key
        for key in keys
        if not list((pages / key / "panels").glob("*/panel.py"))
    ]
    out.append(check("structure: every page has a panel", not no_panel, ", ".join(no_panel)))
    tokens = lab / "tokens"
    wanted = {
        "palette.py",
        "spacing.py",
        "type.py",
        "shape.py",
        "motion.py",
        "breakpoints.py",
        "theme.py",
    }
    found = {item.name for item in tokens.iterdir() if item.is_file()}
    out.append(check("structure: the token modules exist", wanted <= found, ", ".join(sorted(wanted - found))))
    offenders: list[str] = []
    for folder in ("components", "pages"):
        for path in (lab / folder).rglob("*.py"):
            if _HEX.search(path.read_text(encoding="utf-8")):
                offenders.append(str(path.relative_to(lab)))
    if _HEX.search((lab / "app.py").read_text(encoding="utf-8")):
        offenders.append("app.py")
    out.append(check("structure: no hex colour outside tokens", not offenders, ", ".join(offenders[:3])))
    return out


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------
def _inside_scroll(widget) -> bool:  # noqa: ANN001 - a Textual widget
    """True when an ancestor clips its children (a scroll host), so tall is fine."""
    node = widget.parent
    while node is not None:
        try:
            overflow = str(node.styles.overflow_y)
        except Exception:  # noqa: BLE001 - a node without styles
            overflow = ""
        if overflow in ("auto", "scroll"):
            return True
        node = node.parent
    return False


def _frame_problems(app, columns: int, rows: int) -> list[str]:  # noqa: ANN001 - Textual app
    problems: list[str] = []
    try:
        strips = app.screen._compositor.render_strips()
    except Exception as exc:  # noqa: BLE001 - a frame that cannot render is a failure
        return [f"no frame: {exc}"]
    for strip in strips:
        if len(strip.text.rstrip()) > columns:
            problems.append(f"line wider than {columns}")
            break
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        if region.x < 0 or region.y < 0:
            problems.append(f"{type(widget).__name__} above the screen")
            break
        if region.right > columns or region.bottom > rows:
            if _inside_scroll(widget):
                # A scroll host clips it; the visible part is on screen.
                continue
            problems.append(
                f"{type(widget).__name__} outside {columns}x{rows}"
            )
            break
    return problems


async def _shell_frame(page: str, columns: int, rows: int) -> list[str]:
    from .app import HyperLab

    app = HyperLab(splash=False, onboarding=False)
    async with app.run_test(size=(columns, rows)) as pilot:
        await pilot.pause()
        app._apply_page(page)
        await pilot.pause()
        return _frame_problems(app, columns, rows)


async def _pushed_frame(page, key: str, columns: int, rows: int) -> list[str]:  # noqa: ANN001
    from .app import HyperLab

    app = HyperLab(splash=False, onboarding=False)
    async with app.run_test(size=(columns, rows)) as pilot:
        await pilot.pause()
        app.push_page(page)
        await pilot.pause()
        return _frame_problems(app, columns, rows)


def section_frame() -> list[Check]:
    from .app import HyperLab
    from .pages.setup import SetupPage
    from .pages.task import TaskPage, TaskModel

    out: list[Check] = []
    pages = HyperLab(splash=False, onboarding=False).visible_pages()
    for page in pages:
        for columns, rows in FRAME_SIZES:
            problems = asyncio.run(_shell_frame(page, columns, rows))
            out.append(
                check(f"frame: {page} at {columns}x{rows}", not problems, "; ".join(problems))
            )
    extras: dict[str, Callable[[], Any]] = {
        "setup": SetupPage,
        "task": lambda: TaskPage(TaskModel.for_stages("Task", ("configure", "build"))),
    }
    for key, factory in extras.items():
        for columns, rows in FRAME_SIZES:
            problems = asyncio.run(_pushed_frame(factory(), key, columns, rows))
            out.append(
                check(f"frame: {key} at {columns}x{rows}", not problems, "; ".join(problems))
            )
    return out


# --------------------------------------------------------------------------
# keys
# --------------------------------------------------------------------------
_HARD_KEYS = frozenset({"q", "ctrl+c", *(str(number) for number in range(10))})


def section_keys() -> list[Check]:
    from . import keymap
    from .app import HyperLab

    out: list[Check] = []
    offenders: list[str] = []
    for screen, rows in keymap.SCREEN_KEYS.items():
        seen: set[str] = set()
        for row in rows:
            if row.key in _HARD_KEYS:
                offenders.append(f"{screen}:{row.key}")
            if row.key in seen:
                offenders.append(f"{screen}:{row.key} twice")
            seen.add(row.key)
            if not row.action:
                offenders.append(f"{screen}:{row.key} has no action")
    out.append(check("keys: no digit, q or ctrl+c shadow in the key map", not offenders, ", ".join(offenders[:4])))

    app_keys = [str(binding.key) for binding in HyperLab.BINDINGS]
    out.append(check("keys: q quits once", app_keys.count("q") == 1))
    out.append(check("keys: ctrl+c is a key once", app_keys.count("ctrl+c") == 1))

    page_offenders: list[str] = []
    from . import app as app_module

    app = app_module.HyperLab(splash=False, onboarding=False)
    for name, cls in app._pages().items():
        if name in keymap.OPTIONAL_SCREENS:
            continue
        for binding in getattr(cls, "BINDINGS", ()):
            if str(binding.key) in keymap.RESERVED_APP_KEYS:
                shadow = keymap.SOFT_SHADOWS.get(name, {})
                if str(binding.key) not in shadow:
                    page_offenders.append(f"{name}:{binding.key}")
    out.append(check("keys: a page binds an app key only when documented", not page_offenders, ", ".join(page_offenders[:4])))

    titles = [keymap.SCREEN_TITLES.get(screen, "") for screen in keymap.SCREEN_KEYS]
    out.append(check("keys: every screen has a title", all(titles), ", ".join(t for t in titles if not t)))
    return out


# --------------------------------------------------------------------------
# vision
# --------------------------------------------------------------------------
def section_vision() -> list[Check]:
    from .services import archs

    expected = {
        "qwen35moe": True,
        "clover_moe": False,
        "flint": False,
        "inkling2": True,
        "llama": False,
    }
    out: list[Check] = []
    for arch, wanted in expected.items():
        got = archs.test_vision(arch)
        out.append(check(f"vision: {arch} takes a projector" if wanted else f"vision: {arch} is text only", got == wanted, f"got {got}"))
    return out


# --------------------------------------------------------------------------
# draft
# --------------------------------------------------------------------------
def section_draft() -> list[Check]:
    from .services import archs

    out: list[Check] = []
    qwen = archs.draft_kinds("qwen35moe")
    out.append(check("draft: Qwen3.6 runs its MTP block and a file", qwen == ("mtp", "file"), str(qwen)))
    flint = archs.draft_kinds("flint")
    out.append(check("draft: Flint runs no drafter", flint == (), str(flint)))
    out.append(check("draft: Flint says why in one sentence", bool(archs.draft_why("flint").strip())))
    inkling = archs.draft_kinds("inkling2")
    out.append(
        check(
            "draft: Inkling 2 takes a file and no MTP",
            "file" in inkling and "mtp" not in inkling,
            str(inkling),
        )
    )
    return out


# --------------------------------------------------------------------------
# loop
# --------------------------------------------------------------------------
def section_loop(lab=None) -> list[Check]:  # noqa: ANN001 - a LabPaths
    from . import catalog
    from .services import args as args_service
    from .services import runconfig

    lab = lab or catalog.paths()
    out: list[Check] = []
    model = Path(lab.lab_home) / "model.gguf"
    row = {
        "id": "self-test",
        "name": "Self test",
        "title": "Self test model",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(model),
        "ctx": 131072,
        "threads": 6,
        "batch": 1024,
        "temp": 0.6,
        "port": 8080,
        "kv": "q4_0",
    }
    try:
        args_service.initialize(row)
        args_service.sync_fields_to_args(row)
        path = runconfig.write_run_config(lab, row)
        written = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - a failed write is a failed check
        out.append(check("loop: the run config is written", False, str(exc)))
        return out
    out.append(check("loop: the run config is written", True))
    out.append(check("loop: the launcher id survives", written.get("launcher_id") == "self-test", str(written.get("launcher_id"))))
    out.append(check("loop: the port survives", written.get("port") == 8080, str(written.get("port"))))
    out.append(check("loop: the arch survives", written.get("arch") == "qwen35moe", str(written.get("arch"))))
    argv = written.get("args") or []
    out.append(check("loop: the model file is the first argument", argv[:2] == ["--model", str(model)], str(argv[:2])))
    out.append(check("loop: the config names the run log", str(written.get("log", "")).endswith("self-test.engine.log")))
    return out


SECTIONS: tuple[tuple[str, Callable[[], list[Check]]], ...] = (
    ("structure", section_structure),
    ("frame", section_frame),
    ("keys", section_keys),
    ("vision", section_vision),
    ("draft", section_draft),
    ("loop", section_loop),
)


def run(
    sections: Iterable[str] | None = None,
    *,
    out: Callable[[str], None] = print,
) -> int:
    """Run the sections, print one line per check, return the exit code."""
    wanted = tuple(sections) if sections else tuple(name for name, _ in SECTIONS)
    previous = os.environ.get("LAB_HOME")
    temp = tempfile.mkdtemp(prefix="strata-lab-selftest-")
    os.environ["LAB_HOME"] = temp
    checks: list[Check] = []
    try:
        for name, func in SECTIONS:
            if name not in wanted:
                continue
            try:
                checks.extend(func())
            except Exception as exc:  # noqa: BLE001 - a broken section is a FAIL line
                checks.append(check(f"{name}: the section ran", False, f"{type(exc).__name__}: {exc}"))
    finally:
        if previous is None:
            os.environ.pop("LAB_HOME", None)
        else:
            os.environ["LAB_HOME"] = previous
        try:
            import shutil

            shutil.rmtree(temp, ignore_errors=True)
        except Exception:  # noqa: BLE001 - the temp folder is not important
            pass
    for item in checks:
        out(item.line)
    failed = sum(1 for item in checks if not item.ok)
    passed = len(checks) - failed
    out(f"self-test: {passed} passed, {failed} failed, {len(checks)} checks")
    return 0 if failed == 0 else 1


__all__ = [
    "Check",
    "FRAME_SIZES",
    "SECTIONS",
    "check",
    "run",
    "section_draft",
    "section_frame",
    "section_keys",
    "section_loop",
    "section_structure",
    "section_vision",
]
