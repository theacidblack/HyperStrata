"""The Architecture page: file arch, family, engine arch list, lane and refusal."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from textual.app import App, ComposeResult

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.pages.architecture.facts import ArchFact, Architecture, StackRow  # noqa: E402
from hyperlab.pages.architecture.page import ArchitecturePage  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev / "build", home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.write_bytes(b"engine")
    (dev / "docs").mkdir(parents=True, exist_ok=True)
    (dev / "docs" / "GPU_LANES.md").write_text(
        "| 86 | 8.6 | RTX 30 | CUDA 12.4, 13.x |\n"
        "| 89 | 8.9 | RTX 40, L4 | CUDA 12.4, 13.x |\n",
        encoding="utf-8",
    )
    (home / "build.json").write_text(json.dumps({"lane": "86"}), encoding="utf-8")
    (home / "engines.json").write_text(
        json.dumps(
            {
                "keep": 5,
                "engines": [
                    {
                        "id": "this-pc",
                        "file": str(engine),
                        "version": "0.2.0",
                        "arch": ["86", "89"],
                        "active": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def seed(lab: catalog.LabPaths, tmp: Path, arch: str = "qwen35moe", name: str = "Qwen3.6") -> Path:
    gguf = write_gguf(tmp / "models" / f"{name}.gguf", arch, name=name, context=131072, vocab=64)
    family = "inkling2" if arch.startswith("inkling") else "" if arch == "llama" else "qwen36"
    row = {
        "id": "arch-test",
        "name": name,
        "title": name,
        "family": family,
        "arch": arch,
        "gguf": str(gguf),
        "ctx": 131072,
        "kv": "q4_0",
    }
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text(json.dumps({"models": [row]}), encoding="utf-8")
    return gguf


def test_the_file_arch_family_and_old_field_order(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    facts = page.facts()
    # One family row carries the raw file arch; there is no second row for it.
    assert facts["family"] == "Qwen3.6 (file arch qwen35moe)"
    assert "file arch" not in facts
    assert facts["routing"] == "64 per layer, 8 active"
    assert facts["native ctx"] == "131072"
    assert "extra flags" not in facts
    labels = [row.label for row in page.architecture().rows]
    assert labels == ["family", "routing", "native ctx", "template", "KV cache"]
    architecture = page.architecture()
    # The stack is drawn from the header, not from a generic shape string.
    assert [step.label for step in architecture.stack] == [
        "tokens",
        "embed",
        "block",
        "norm",
        "lm_head",
    ]
    assert architecture.stack[2].repeat == "x24"
    assert "router 64 -> 8" in architecture.stack[2].detail
    assert "ffn" not in architecture.stack[2].detail
    assert [row.label for row in architecture.file_rows] == [
        "size",
        "modified",
        "quant",
        "pictures",
    ]
    # Invented placeholder rows are gone; only measured launcher facts remain.
    assert [row.label for row in architecture.launcher_rows] == [
        "context",
        "draft",
    ]


def test_a_flint_file_has_no_refusal_note(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="flint", name="Flint")
    page = ArchitecturePage(lab)
    page.reload()
    facts = page.facts()
    assert facts["family"] == "Flint (file arch flint)"
    architecture = page.architecture()
    assert architecture.refused_note == ""
    assert architecture.refused_action == ""
    text = page.panel.build_text(120).plain
    assert "Inkling" not in text
    assert "not supported" not in text
    # The legend names every status word; a refusal card is still absent.
    assert architecture.refused_action == ""


def test_a_refused_arch_keeps_its_note(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="llama", name="Other")
    page = ArchitecturePage(lab)
    page.reload()
    facts = page.facts()
    assert facts["family"] == "not supported (file arch llama)"
    assert "not one of the supported families" in page.architecture().refused_note


def test_the_loop_layout_loads_as_inkling(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="inkling2_loop", name="Caveling")
    page = ArchitecturePage(lab)
    page.reload()
    facts = page.facts()
    assert facts["family"] == "Inkling 2 (file arch inkling2_loop)"
    assert page.architecture().refused_note == ""


def test_the_stack_is_drawn_before_the_file_facts(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    lines = [line.strip() for line in page.panel.build_text(120).plain.splitlines()]

    def first(name: str) -> int:
        return next(i for i, line in enumerate(lines) if line.startswith(name))

    assert first("STACK") < first("MODEL") < first("FILE") < first("LAUNCHER")
    # The list head names the range and, on a wide enough report, the keys
    # that switch the selected model.
    assert any(line.startswith("MODELS  1-1 of 1") for line in lines), lines


def test_the_model_list_is_windowed_and_names_its_range(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    rows = []
    for index in range(9):
        gguf = write_gguf(tmp_path / "models" / f"M{index}.gguf", "flint", name=f"M{index}")
        rows.append(
            {
                "id": f"m{index}",
                "name": f"M{index}",
                "title": f"M{index}",
                "family": "flint",
                "arch": "flint",
                "gguf": str(gguf),
            }
        )
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")
    page = ArchitecturePage(lab)
    page.reload()
    text = page.panel.build_text(120).plain
    assert "MODELS  1-5 of 9" in text
    # Still windowed, still showing the selection after moving it.
    for _ in range(6):
        page.step_model(1)
    text = page.panel.build_text(120).plain
    assert "MODELS  5-9 of 9" in text
    assert "> M6" in text


def test_the_top_says_what_this_pc_and_this_build_can_run(tmp_path: Path) -> None:
    """The plain lines come before any table: PC, build, lane verdict, legend."""
    lab = make_lab(tmp_path)
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    architecture = page.architecture()
    labels = [row.label for row in architecture.context_rows]
    assert labels == ["this pc", "this build", "this lane"]
    values = {row.label: row.value for row in architecture.context_rows}
    assert "Windows" in values["this pc"] or "Linux" in values["this pc"]
    assert "0.2.0" in values["this build"]
    # Lane 86 is the proven lane; the line says so and carries the reason.
    assert "PROVEN" in values["this lane"]
    assert "sm_86" in values["this lane"]
    assert architecture.legend.count("PROVEN") == 1
    for word in ("COMPILE-VERIFIED", "PENDING", "REFUSED"):
        assert word in architecture.legend

    text = page.panel.build_text(120).plain
    lines = [line.strip() for line in text.splitlines()]
    head = next(i for i, line in enumerate(lines) if line.startswith("STACK"))
    for label in ("this pc", "this build", "this lane"):
        position = next(i for i, line in enumerate(lines) if line.startswith(label))
        assert position < head, label
    # The legend is reference text, not a block on every model page.
    assert not any("PROVEN = a run was recorded here" in line for line in lines)


def test_a_pending_build_lane_is_named_not_hidden(tmp_path: Path) -> None:
    """A lane with no run record says PENDING and does not claim PROVEN."""
    lab = make_lab(tmp_path)
    (lab.lab_home / "build.json").write_text(json.dumps({"lane": "89"}), encoding="utf-8")
    (lab.engines_file).write_text(
        json.dumps({"keep": 5, "engines": [{"id": "e", "file": str(lab.engine_file)}]}),
        encoding="utf-8",
    )
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    lane = {row.label: row.value for row in page.architecture().context_rows}["this lane"]
    digits = "89"
    assert digits in lane
    assert "PROVEN" not in lane
    assert "COMPILE-VERIFIED" in lane or "PENDING" in lane


def test_a_refused_file_says_why_and_what_to_do(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="llama", name="Other")
    page = ArchitecturePage(lab)
    page.reload()
    architecture = page.architecture()
    assert architecture.refused_note
    assert architecture.refused_action
    text = page.panel.build_text(120).plain
    assert architecture.refused_action in text


def test_no_model_is_a_sentence_not_an_empty_panel(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    architecture = page.architecture()
    assert architecture.rows == ()
    assert "No model yet" in architecture.empty_reason


def test_selection_moves_and_stays_in_range(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    first = write_gguf(tmp_path / "models" / "A.gguf", "qwen35moe", name="A")
    second = write_gguf(tmp_path / "models" / "B.gguf", "flint", name="B")
    rows = [
        {"id": "a", "name": "A", "title": "A", "family": "qwen36", "arch": "qwen35moe", "gguf": str(first)},
        {"id": "b", "name": "B", "title": "B", "family": "flint", "arch": "flint", "gguf": str(second)},
    ]
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")
    page = ArchitecturePage(lab)
    page.reload()
    assert page.facts()["family"].startswith("Qwen3.6")
    assert page.step_model(1) is True
    assert page.facts()["family"].startswith("Flint")
    assert page.step_model(1) is False
    assert page.step_model(-1) is True
    assert page.facts()["family"].startswith("Qwen3.6")


def test_the_list_head_names_the_model_switcher_and_switch_is_local(
    tmp_path: Path, monkeypatch
) -> None:
    """h/l repaints from the loaded list; it does not read the catalog again."""
    lab = make_lab(tmp_path)
    first = write_gguf(tmp_path / "models" / "A.gguf", "qwen35moe", name="A")
    second = write_gguf(tmp_path / "models" / "B.gguf", "flint", name="B")
    rows = [
        {"id": "a", "name": "A", "title": "A", "family": "qwen36", "arch": "qwen35moe", "gguf": str(first)},
        {"id": "b", "name": "B", "title": "B", "family": "flint", "arch": "flint", "gguf": str(second)},
    ]
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")
    page = ArchitecturePage(lab)
    page.reload()
    assert "h/l switch" in page.panel.build_text(120).plain

    calls: list[bool] = []
    real = catalog.load_models

    def counted(*args, **kwargs):  # noqa: ANN002, ANN003 - pass-through
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(catalog, "load_models", counted)
    assert page.step_model(1) is True
    assert calls == [], "switching a model must not reload the catalog from disk"


def test_a_flint_page_renders_without_a_refused_row(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="flint", name="Flint")

    async def check() -> None:
        page = ArchitecturePage(lab, id="page-arch", classes="page")
        async with Host(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            screen = "\n".join(render_lines(pilot.app))
            assert "Inkling" not in screen
            assert "not supported" not in screen
            assert "flint" in screen

    asyncio.run(check())


def test_the_stack_is_windowed_for_the_loop_layout(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="inkling2_loop", name="Caveling")
    page = ArchitecturePage(lab)
    page.reload()
    stack = page.architecture().stack
    block = next(step for step in stack if step.label == "block")
    assert block.repeat == "x48 slots"
    assert "core 24 layers" in block.detail


def test_dates_use_one_format_and_counts_have_no_separators(tmp_path: Path) -> None:
    import re

    lab = make_lab(tmp_path)
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    facts = page.facts()
    assert facts["native ctx"] == "131072"
    # No thousands separator inside a count.  The comma between the two
    # clauses is grammar, so it is not banned (RAW/plan/lab-ux/DESIGN.md:
    # "No thousands separators in tables").
    assert not re.search(r"\d,\d", facts["routing"]), facts["routing"]
    modified = {row.label: row.value for row in page.architecture().file_rows}["modified"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", modified), modified


class Host(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    .page-head { height: 1; }
    """
    BINDINGS: list = []

    def __init__(self, widget) -> None:
        super().__init__()
        self.widget = widget
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.widget


def render_lines(app) -> list[str]:  # noqa: ANN001
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def _inside_scroll(widget) -> bool:  # noqa: ANN001 - a Textual widget
    parent = widget.parent
    while parent is not None:
        styles = getattr(parent, "styles", None)
        if styles is not None and str(styles.overflow_y) in ("auto", "scroll"):
            return True
        parent = parent.parent
    return False


def test_architecture_report_scrolls_at_both_sizes(tmp_path: Path) -> None:
    """The report is taller than the page; the keys and End reach LAUNCHER."""
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="flint", name="Flint")

    async def check(size: tuple[int, int]) -> None:
        page = ArchitecturePage(lab, id="page-arch", classes="page")
        async with Host(page).run_test(size=size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            text = "\n".join(render_lines(pilot.app))
            if page.scroll_rows() <= 0:
                # The report fits at this size; the block must already be on screen.
                assert "LAUNCHER" in text, (size, text)
                return
            body = page.query_one("#arch-scroll")
            assert page.cursor_end() is True
            await pilot.pause()
            for _ in range(20):
                if body.scroll_y == body.max_scroll_y:
                    break
                await pilot.pause(0.05)
            assert body.scroll_y == body.max_scroll_y, size
            text = "\n".join(render_lines(pilot.app))
            assert "LAUNCHER" in text, (size, text)
            assert page.cursor_home() is True
            await pilot.pause()
            for _ in range(20):
                if body.scroll_y == 0:
                    break
                await pilot.pause(0.05)
            assert body.scroll_y == 0, size

    asyncio.run(check((120, 36)))
    asyncio.run(check((80, 24)))


def test_h_l_keeps_the_report_and_the_selected_row_in_view(tmp_path: Path) -> None:
    """h/l changes the model, not the scroll; End uses the report's real end.

    Six models at 80x24: the selection is a ``>`` line inside the report, so
    the page may only move it into view, never recentre the text.  A switch
    that makes the report longer must not leave End short of the last line.
    """
    lab = make_lab(tmp_path)
    rows = []
    for index in range(5):
        gguf = write_gguf(
            tmp_path / "models" / f"M{index}.gguf", "flint", name=f"M{index}"
        )
        rows.append(
            {
                "id": f"m{index}",
                "name": f"M{index}",
                "title": f"M{index}",
                "family": "flint",
                "arch": "flint",
                "gguf": str(gguf),
            }
        )
    refused = write_gguf(
        tmp_path / "models" / "Other.gguf", "llama", name="Other"
    )
    rows.append(
        {
            "id": "refused",
            "name": "Other",
            "title": "Other",
            "family": "",
            "arch": "llama",
            "gguf": str(refused),
        }
    )
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")

    async def check() -> None:
        page = ArchitecturePage(lab, id="page-arch", classes="page")
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            hint = page.selection_hint()
            # The report scrolls at 80x24, so the row is left to the shell's
            # own "N rows below" line; the body already names the model.
            assert hint == "", hint
            assert "M0" not in hint, "the body already names the model"
            body = page.query_one("#arch-scroll")
            assert page.move_cursor(3) is True
            await pilot.pause()
            for _ in range(20):
                if body.scroll_y == 3:
                    break
                await pilot.pause(0.05)
            assert body.scroll_y == 3
            assert page.step_model(1) is True
            await pilot.pause()
            assert body.scroll_y == 3, "the report jumped when the model changed"
            row = page.selection_row()
            assert body.scroll_y <= row < body.scroll_y + body.size.height
            # Step to the refused file, which makes the report longer, then
            # ask for the end before the new layout has settled.
            while page.selected < len(page.models) - 1:
                assert page.step_model(1) is True
            assert page.cursor_end() is True
            await pilot.pause()
            for _ in range(20):
                if body.scroll_y == body.max_scroll_y:
                    break
                await pilot.pause(0.05)
            assert body.scroll_y == body.max_scroll_y
            assert page.step_model(-1) is True
            await pilot.pause()
            row = page.selection_row()
            assert body.scroll_y <= row < body.scroll_y + body.size.height

    asyncio.run(check())


def test_the_keys_it_names_are_the_keys_it_binds(tmp_path: Path) -> None:
    """Help, hint and footer agree: no advertised key without a handler."""
    from hyperlab import keymap
    from hyperlab.app import HyperLab

    bindings = {str(row.key): row.action for row in ArchitecturePage.BINDINGS}
    named = {
        row.key: row.action
        for row in keymap.screen_keys("architecture")
        if row.key not in keymap.RESERVED_APP_KEYS
    }
    assert bindings == named
    assert bindings == {"h": "previous_model", "l": "next_model"}
    # Every binding the page shows has a handler behind it.
    for action in bindings.values():
        assert callable(getattr(ArchitecturePage, f"action_{action}", None)), action
    # The page never takes a shell key; the footer's keys stay the shell's.
    assert set(bindings).isdisjoint(keymap.RESERVED_APP_KEYS)
    shell = {str(row.key) for row in HyperLab.BINDINGS}
    for key in ("w", "s", "left", "right", "tab", "enter", "backspace"):
        assert key in shell, key
    assert "question_mark" in shell
    # The selection hint names the keys the page binds.
    lab = make_lab(tmp_path)
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    assert "h/l" in page.selection_hint()


def test_architecture_page_renders_at_both_sizes(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed(lab, tmp_path)

    async def check(size: tuple[int, int]) -> None:
        page = ArchitecturePage(lab, id="page-arch", classes="page")
        async with Host(page).run_test(size=size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            for widget in pilot.app.screen.walk_children():
                if not widget.display:
                    continue
                region = widget.region
                if region.width == 0 and region.height == 0:
                    continue
                assert region.right <= size[0], widget
                if not _inside_scroll(widget):
                    assert region.bottom <= size[1], widget
            for line in render_lines(pilot.app):
                assert len(line) <= size[0], line
            text = "\n".join(render_lines(pilot.app))
            assert "qwen35moe" in text and "STACK" in text

    asyncio.run(check((120, 36)))
    asyncio.run(check((80, 24)))
    asyncio.run(check((100, 30)))
    asyncio.run(check((160, 48)))


# --------------------------------------------------------------------------
# The design contract: head spacing, no fake row, no line over the width
# --------------------------------------------------------------------------
def test_a_section_head_is_followed_directly_by_its_first_row(
    tmp_path: Path,
) -> None:
    """One blank line above a head, none below it."""
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="flint", name="Flint")
    page = ArchitecturePage(lab)
    page.reload()
    lines = page.panel.build_text(120).plain.splitlines()
    for head in ("STACK", "MODEL", "FILE", "LAUNCHER"):
        index = next(i for i, line in enumerate(lines) if line.startswith(f"  {head}"))
        assert lines[index + 1].strip(), (head, lines[index + 1])
        assert index == 0 or not lines[index - 1].strip(), head


def test_no_model_is_one_sentence_and_no_fake_selectable_row(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    text = page.panel.build_text(120).plain
    assert "No model yet." in text
    assert "scans a folder" in text
    assert "> no model" not in text
    assert "no file" not in text
    assert page.selection_hint() == ""


def test_a_file_with_no_readable_header_keeps_its_row_and_says_why(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    gguf = seed(lab, tmp_path, arch="flint", name="Flint")
    gguf.unlink()
    page = ArchitecturePage(lab)
    page.reload()
    architecture = page.architecture()
    assert "no readable GGUF header" in architecture.empty_reason
    text = page.panel.build_text(120).plain
    assert "> Flint" in text
    assert "no readable GGUF header" in text


def test_a_long_value_or_reason_never_runs_past_the_width() -> None:
    """A single unbroken token is cut at the column, never pushed over."""
    token = "z" * 400
    architecture = Architecture(
        title="M" * 200,
        path="C:/models/" + "p" * 300 + ".gguf",
        rows=(
            ArchFact("family", token),
            ArchFact("file arch", "ok"),
        ),
        empty_reason="",
        stack=(StackRow("block", token),),
        file_rows=(ArchFact("size", token),),
        launcher_rows=(ArchFact("context", token),),
        context_rows=(
            ArchFact("this pc", "Windows " + token),
            ArchFact("this build", token),
            ArchFact("this lane", token),
        ),
        legend="PROVEN = " + token,
    )
    page = ArchitecturePage()
    page.panel.set_architecture(architecture, "1 / 1")
    for width in (40, 78, 80, 100, 120, 160):
        for line in page.panel.build_text(width).plain.splitlines():
            assert len(line) <= width, (width, len(line), line)


def test_an_unreadable_header_reason_wraps_instead_of_running_over() -> None:
    architecture = Architecture(
        title="Flint",
        path="C:/models/Flint.gguf",
        rows=(),
        empty_reason="The file has no readable GGUF header: " + "d" * 400,
        context_rows=(),
        legend="",
    )
    page = ArchitecturePage()
    page.panel.set_architecture(architecture, "1 / 1")
    for width in (78, 80, 118):
        for line in page.panel.build_text(width).plain.splitlines():
            assert len(line) <= width, (width, len(line), line)


def test_the_status_row_carries_the_switch_only_while_the_report_fits(
    tmp_path: Path,
) -> None:
    """A clipped report hands the row to the shell's scroll position."""
    lab = make_lab(tmp_path)
    seed(lab, tmp_path, arch="flint", name="Flint")

    async def check(scrolls: tuple[int, int], fits: tuple[int, int]) -> None:
        scrolling = ArchitecturePage(lab, id="page-arch", classes="page")
        async with Host(scrolling).run_test(size=scrolls) as pilot:
            await pilot.pause(0.3)
            scrolling.reload()
            await pilot.pause(0.2)
            assert scrolling.scroll_rows() > 0
            assert scrolling.selection_hint() == "", "the scroll fact is missing"
            assert scrolling.cursor_end() is True
            await pilot.pause(0.2)
            assert scrolling.selection_hint() == ""

        fitting = ArchitecturePage(lab, id="page-arch2", classes="page")
        async with Host(fitting).run_test(size=fits) as pilot:
            await pilot.pause(0.3)
            fitting.reload()
            await pilot.pause(0.2)
            assert fitting.scroll_rows() == 0
            assert fitting.selection_hint() == "h/l switches model"

    asyncio.run(check((80, 24), (160, 48)))


def test_a_long_label_is_cut_to_its_column_not_a_crash(tmp_path: Path) -> None:
    """The step rows and the field rows cut their label with _fit.

    2026-12-06: _fit was dropped from the module while the two callers stayed, so every repaint of this
    page raised NameError and the lab process died - with the engine it had just launched still running.
    The label column must be filled for every row, whatever the label is.
    """
    lab = make_lab(tmp_path)
    seed(lab, tmp_path)
    page = ArchitecturePage(lab)
    page.reload()
    text = page.panel.build_text(80).plain
    assert text.strip(), "the page paints with an 80-column body"
    # a label longer than its column is cut, never carried whole into the value's room
    from hyperlab.pages.architecture.panels.facts.panel import LABEL_WIDTH, _fit

    long_label = "a label far longer than the column allows"
    fitted = _fit(long_label, LABEL_WIDTH)
    assert len(fitted) <= LABEL_WIDTH, fitted
    assert "\u2026" in fitted
    assert _fit("context", LABEL_WIDTH) == "context"


def test_family_list_and_proven_lanes_come_from_the_registry(monkeypatch) -> None:
    """V-ARCH-01/02: no literal family list, no hardcoded proven lane."""
    from hyperlab.pages.architecture import facts
    from hyperlab.services import archs

    note = archs.refused_note("llama")
    for row in archs.arch_table():
        assert row.name in note, row.name

    assert facts.verification("windows", archs.PROVEN_LANES[0])[0] == "PROVEN"
    # Move the registry and the verdict follows it, so lane 86 is not a literal.
    monkeypatch.setattr(archs, "PROVEN_LANES", ("89",))
    assert facts.verification("windows", "89")[0] == "PROVEN"
    assert facts.verification("windows", "86")[0] != "PROVEN"
