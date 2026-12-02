"""The editor's two-category layout and the arch matrix that fills it.

Fails on revert: side-by-side at 120+, stacked at 80, no overlap, the right
flag groups, the drafter paths per family, an engine-missing flag, and the
picture rule (a separate hyper-vision process, never ``--mmproj`` in help).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from textual.widgets import DataTable

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog, platform  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.editor import layout  # noqa: E402
from hyperlab.pages.editor.panels.editor_fields.panel import EditorFieldsPanel  # noqa: E402
from hyperlab.pages.editor.panels.flag_reference.panel import FlagReferencePanel  # noqa: E402
from hyperlab.services import flags as flag_service  # noqa: E402
from hyperlab.services import models  # noqa: E402
from hyperlab.services import runconfig  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    home = tmp / "lab"
    dev = tmp / "dev"
    home.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def seed(tmp: Path, family: str = "qwen35moe", **kwargs) -> tuple[catalog.LabPaths, dict]:
    lab = make_lab(tmp)
    write_gguf(tmp / "models" / f"{family}.gguf", family, **kwargs)
    models.scan_folder(lab, str(tmp / "models"))
    return lab, models.load_rows(lab).rows[0]


def open_editor(pilot, lab) -> object:  # noqa: ANN001 - a Textual pilot
    page = pilot.app.query_one("#page-models")
    row = models.load_rows(lab).rows[0]
    page.open_editor(str(row["id"]))
    return page


def boxes(app):  # noqa: ANN001 - Textual app
    editor = app.query_one("#page-editor")
    return (
        editor.query_one(EditorFieldsPanel).region,
        editor.query_one(FlagReferencePanel).region,
        editor.query_one("#editor-fields", DataTable),
        editor.query_one("#editor-reference", DataTable),
    )


def assert_on_screen(app, columns: int, rows: int) -> None:  # noqa: ANN001
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.x >= 0 and region.y >= 0, f"{widget} starts outside the screen"
        assert region.right <= columns, f"{widget} leaves the right edge"
        assert region.bottom <= rows, f"{widget} leaves the bottom edge"


def assert_no_overlap(left, right) -> None:  # noqa: ANN001
    overlap_w = min(left.right, right.right) - max(left.x, right.x)
    overlap_h = min(left.bottom, right.bottom) - max(left.y, right.y)
    assert overlap_w <= 0 or overlap_h <= 0, f"{left} overlaps {right}"


# --------------------------------------------------------------------------
# Breakpoints and geometry
# --------------------------------------------------------------------------
@pytest.mark.parametrize("size", [(120, 36), (160, 48)])
def test_wide_window_puts_essentials_left_and_advanced_right(tmp_path: Path, size) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=size) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()

            left, right, _fields, _flags = boxes(pilot.app)
            assert left.width > 0 and right.width > 0
            assert left.y == right.y, "the two panes share one row"
            assert left.right <= right.x, "essentials sit left of advanced"
            assert left.width == pytest.approx(right.width, abs=2)
            assert_no_overlap(left, right)
            assert_on_screen(pilot.app, *size)

    asyncio.run(check())


@pytest.mark.parametrize("size", [(80, 24), (100, 30)])
def test_narrow_window_stacks_essentials_above_advanced(tmp_path: Path, size) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=size) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()

            left, right, fields, flags = boxes(pilot.app)
            assert left.width > 0 and right.width > 0
            assert left.x == right.x, "one column: both panes share the left edge"
            assert left.bottom <= right.y, "essentials come first, advanced below"
            assert_no_overlap(left, right)
            assert_on_screen(pilot.app, *size)
            # Nothing is squeezed away: each pane scrolls its own rows.
            assert fields.virtual_size.height > fields.size.height
            assert flags.virtual_size.height > flags.size.height
            assert fields.virtual_size.width <= fields.size.width
            assert flags.virtual_size.width <= flags.size.width

    asyncio.run(check())


def test_editor_fits_every_supported_size_without_overlap(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            for columns, rows in ((80, 24), (100, 30), (120, 36), (160, 48)):
                await pilot.resize_terminal(columns, rows)
                await pilot.pause()
                left, right, _fields, _flags = boxes(pilot.app)
                assert_no_overlap(left, right)
                assert_on_screen(pilot.app, columns, rows)

    asyncio.run(check())


# --------------------------------------------------------------------------
# Structure: left essentials, right advanced groups
# --------------------------------------------------------------------------
def test_left_holds_the_essentials_and_right_holds_the_rest(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, nextn=1)
    left_keys = [item.key for item in layout.left_rows(row) if item.key]
    for key in (
        "gguf",
        "vision",
        "preserve_thinking",
        "ctx",
        "draft",
        "lookup",
        "temp",
        "top_p",
        "top_k",
        "min_p",
        "batch",
        "window",
        "tail_skip",
    ):
        assert key in left_keys, f"{key} belongs on the left"
    for key in ("threads", "swaps", "stage_mib", "ram_experts"):
        assert key not in left_keys, f"{key} belongs on the right"

    right = layout.right_rows(row, _lab)
    names = [item.flag.name for item in right]
    assert names, "the advanced pane is never empty"
    assert not set(names) & layout.LEFT_FLAGS
    # Groups appear once, in the fixed order.
    headings = [item.group for item in right if item.group]
    assert headings == [
        title for title in layout.right_group_names() if title in headings
    ]
    assert headings[0] == "MEMORY / CACHE"
    assert len(names) == len(set(names))


def test_every_registry_flag_is_left_or_has_a_right_group() -> None:
    for flag_row in flag_service.all_rows():
        if flag_row.env or flag_row.test or flag_row.src:
            continue
        assert (
            flag_row.name in layout.LEFT_FLAGS or flag_row.name in layout.FLAG_GROUP
        ), f"{flag_row.name} has no editor category"
        if flag_row.name not in layout.LEFT_FLAGS:
            assert layout.FLAG_GROUP[flag_row.name] in layout.RIGHT_GROUP_ORDER


def test_right_groups_follow_the_required_order() -> None:
    assert layout.right_group_names() == (
        "MEMORY / CACHE",
        "CPU / THREADS",
        "CONVERSATION CACHE",
        "STAGING",
        "EXPERT ROUTING",
        "DIAGNOSTICS",
    )


def test_shared_label_column_lines_values_up(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            fields = pilot.app.query_one("#editor-fields", DataTable)
            flags = pilot.app.query_one("#editor-reference", DataTable)
            field_cols = list(fields.columns.values())
            flag_cols = list(flags.columns.values())
            assert field_cols[0].label.plain.replace(" ", "") == "FIELD"
            assert flag_cols[0].label.plain.replace(" ", "") == "FLAG"
            assert field_cols[1].label.plain.replace(" ", "") == "VALUE"
            assert flag_cols[1].label.plain.replace(" ", "") == "VALUE"
            assert field_cols[0].width == flag_cols[0].width

    asyncio.run(check())


# --------------------------------------------------------------------------
# The arch x field matrix
# --------------------------------------------------------------------------
def test_qwen_takes_mtp_preserve_thinking_and_both_draft_paths(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, nextn=1)
    row["draft"] = False
    left = {item.key: item for item in layout.left_rows(row)}
    assert "draft" in left
    assert left["draft"].label in ("MTP on", "draft on")
    assert "preserve_thinking" in left
    assert "vision" in left
    assert "draft_model" in left, "MTP off exposes the separate draft file"
    assert layout.draft_file_allowed(row)
    row["draft"] = True
    assert not layout.draft_file_allowed(row)
    assert "draft_model" not in {item.key for item in layout.left_rows(row)}

    right = {item.flag.name for item in layout.right_rows(row, _lab)}
    assert "--cache-bias" in right
    assert "--attn-requant" not in right


def test_flint_hides_draft_and_pictures_with_one_line_each(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, "flint")
    left = {item.key for item in layout.left_rows(row)}
    assert "draft" not in left and "draft_model" not in left
    assert "preserve_thinking" not in left
    assert "vision" not in left and "mmproj" not in left
    notes = layout.left_notes(row, _lab)
    assert notes["DRAFTER"] == "no draft: Flint runs no drafter"
    assert notes["MODEL"] == "Flint runs text only"

    right = {item.flag.name for item in layout.right_rows(row, _lab)}
    assert "--layer-split" in right
    assert "--cache-bias" not in right
    assert "--attn-requant" not in right


def test_inkling_drafts_from_a_file_only(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, "inkling2")
    left = {item.key for item in layout.left_rows(row)}
    assert "draft" not in left, "Inkling 2 has no MTP switch"
    assert "draft_model" in left, "the file drafter is the only draft path"
    assert "preserve_thinking" not in left
    notes = layout.left_notes(row, _lab)
    assert notes["DRAFTER"] == "no MTP: Inkling 2 drafts from a separate file"

    right = {item.flag.name for item in layout.right_rows(row, _lab)}
    assert "--attn-requant" in right
    assert "--loop-bf16" in right


def test_qwen_without_an_mtp_block_says_the_file_is_the_only_draft(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, nextn=0)
    left = {item.key: item for item in layout.left_rows(row)}
    assert "draft" in left
    assert not left["draft"].ok
    assert "no MTP block" in left["draft"].reason
    assert "draft_model" in left, "the file path stays open"
    assert layout.left_notes(row, _lab)["DRAFTER"] == (
        "no MTP block in this file; a draft file is the only draft path"
    )


# --------------------------------------------------------------------------
# A flag the engine does not list is shown, never dropped
# --------------------------------------------------------------------------
def test_a_flag_missing_from_the_engine_is_shown_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = seed(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"fake engine")
    monkeypatch.setattr(
        runconfig, "probe_engine_options", lambda engine: frozenset({"--kv", "--threads"})
    )

    right = layout.right_rows(row, lab)
    entry = next(item for item in right if item.flag.name == "--prompt-cache")
    assert entry.ok is False
    assert entry.reason == (
        "--prompt-cache is not in this engine build; the lab leaves it out"
    )
    assert any(item.flag.name == "--prompt-cache" for item in right), "never dropped"
    # A flag the engine lists stays available.
    threads = next(item for item in right if item.flag.name == "--threads")
    assert threads.ok is True


def test_engine_missing_flag_renders_as_a_row_with_state_n_a(
    tmp_path: Path, monkeypatch
) -> None:
    lab, _row = seed(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"fake engine")
    monkeypatch.setattr(
        runconfig, "probe_engine_options", lambda engine: frozenset({"--kv"})
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = pilot.app.query_one(FlagReferencePanel)
            assert "--prompt-cache" in panel.keys
            entry = panel.entry("--prompt-cache")
            assert entry is not None and entry.ok is False
            assert "not in this engine build" in entry.reason
            panel.select_name("--prompt-cache")
            assert "not in this engine build" in panel.help_text()

    asyncio.run(check())


# --------------------------------------------------------------------------
# Pictures: a separate CPU process, never --mmproj in the engine help
# --------------------------------------------------------------------------
def _vision_lab(tmp: Path, exe: bool) -> tuple[catalog.LabPaths, dict]:
    lab = make_lab(tmp)
    write_gguf(tmp / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    mmproj = write_gguf(tmp / "models" / "mmproj-Q8_0.gguf", "clip")
    models.scan_folder(lab, str(tmp / "models"))
    row = models.load_rows(lab).rows[0]
    row["vision"] = True
    row["mmproj"] = str(mmproj)
    models.save_rows(lab, [row])
    row = models.load_rows(lab).rows[0]
    if exe:
        vision = lab.dev_root / "build" / f"hyper-vision{platform.binary_suffix()}"
        vision.parent.mkdir(parents=True, exist_ok=True)
        vision.write_bytes(b"fake vision")
    return lab, row


def test_pictures_on_when_the_vision_binary_and_projector_are_there(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path, exe=True)
    # The engine's help is irrelevant to pictures: it must not even be asked.
    monkeypatch.setattr(
        runconfig,
        "probe_engine_options",
        lambda engine: pytest.fail("pictures must not probe the engine"),
    )
    state = layout.vision_state(row, lab)
    assert state.available is True
    assert state.value == "on"
    assert state.note == ""
    left = {item.key: item for item in layout.left_rows(row, lab)}
    assert left["vision"].ok is True
    assert left["vision"].value == "on"


def test_pictures_off_with_one_sentence_when_the_vision_binary_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path, exe=False)
    monkeypatch.setattr(
        runconfig,
        "probe_engine_options",
        lambda engine: pytest.fail("pictures must not probe the engine"),
    )
    expected = (
        f"pictures need hyper-vision{platform.binary_suffix()}, which is not built"
    )
    state = layout.vision_state(row, lab)
    assert state.available is False
    assert state.value == "off"
    assert state.note == expected
    left = {item.key: item for item in layout.left_rows(row, lab)}
    assert left["vision"].ok is False
    assert left["vision"].value == "off"
    assert layout.left_notes(row, lab)["MODEL"] == expected


def test_pictures_row_renders_off_with_its_sentence(tmp_path: Path, monkeypatch) -> None:
    lab, _row = _vision_lab(tmp_path, exe=False)
    monkeypatch.setattr(
        runconfig, "probe_engine_options", lambda engine: frozenset({"--kv"})
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = pilot.app.query_one(EditorFieldsPanel)
            assert panel.notes["MODEL"] == (
                f"pictures need hyper-vision{platform.binary_suffix()}, which is not built"
            )
            vision = next(item for item in panel.rows if item.key == "vision")
            assert vision.value == "off"
            assert vision.ok is False
            assert "vision" in panel.keys

    asyncio.run(check())

def test_a_shortened_value_is_readable_in_full(tmp_path: Path) -> None:
    """The path was cut mid-word with no way to read it (`D:\\Developing ...`)."""
    from textual.widgets import Static

    async def check() -> None:
        lab, _row = seed(tmp_path)
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            open_editor(pilot, lab)
            for _ in range(60):
                if pilot.app.query(EditorFieldsPanel):
                    break
                await pilot.pause(0.05)
            panel = pilot.app.query_one(EditorFieldsPanel)
            for _ in range(60):
                if panel.rows:
                    break
                await pilot.pause(0.05)
            assert panel.rows, "the editor pane has no rows"
            path = next(
                item for item in panel.rows if item.key == "gguf" and item.value
            )
            panel.select_key(path.key or "")
            await pilot.pause()
            shown = str(
                pilot.app.query_one("#editor-value-full", Static).render()
            )
            assert str(path.value) in shown, "the full path must be readable"
            # The narrow pane drops the third header instead of printing "S T A".
            table = pilot.app.query_one("#editor-fields", DataTable)
            assert len(table.columns) == 3, "the state column stays, with room for its header"

    asyncio.run(check())
