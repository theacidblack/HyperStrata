"""The Models-page cluster: one registry, one discovery, one writer, no global.

Each test fails when its fix is reverted:

- the filter list is built from ``archs.ARCH_TABLE`` (Qwen4 is not omitted);
- a catalog read never writes, and repair is its own step;
- no process-wide ``_FAILED`` survives a later successful read;
- discovery owns the candidate logic that models re-exports;
- run config has one writer;
- a cancelled scan saves nothing;
- a cached header lookup never opens the file.
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path

from gguf_stub import write_gguf
from hyperlab import catalog
from hyperlab.pages.models import picker
from hyperlab.services import archs, catalog_store, discovery, models, runconfig


def make_lab(tmp_path: Path) -> catalog.LabPaths:
    home = tmp_path / "lab"
    dev = tmp_path / "dev"
    home.mkdir(parents=True, exist_ok=True)
    return replace(
        catalog.paths(),
        dev_root=dev,
        lab_home=home,
        models_file=tmp_path / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
    )


def test_the_family_filter_is_the_registry_not_a_hand_list() -> None:
    keys = [key for key, _label in picker.FILTERS]
    assert tuple(keys) == ("",) + tuple(row.family for row in archs.ARCH_TABLE)
    assert "qwen4" in keys
    labels = dict(picker.FILTERS)
    assert labels["qwen4"] == "Qwen4"


def test_a_catalog_read_never_writes_and_repair_is_its_own_step(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.runtime_models_file.write_text("{not json", encoding="utf-8")
    Path(str(lab.runtime_models_file) + ".bak").write_text(
        json.dumps({"models": [{"id": "keep", "gguf": "x.gguf", "arch": "flint"}]}),
        encoding="utf-8",
    )

    state = catalog_store.load_catalog(lab)
    assert [row["id"] for row in state.rows] == ["keep"]
    assert state.needs_repair is True
    assert lab.runtime_models_file.exists(), "a read must not move the damaged file"
    assert not list(lab.lab_home.glob("models.json.bad-*"))

    repaired = catalog_store.repair_catalog(lab)
    assert [row["id"] for row in repaired.rows] == ["keep"]
    assert list(lab.lab_home.glob("models.json.bad-*"))
    assert not repaired.needs_repair


def test_no_module_wide_failed_flag_lingers(tmp_path: Path) -> None:
    assert not hasattr(catalog_store, "_FAILED")
    lab = make_lab(tmp_path)
    lab.runtime_models_file.write_text("{not json", encoding="utf-8")
    catalog_store.load_catalog(lab)
    # The file itself is now readable again: the next write is allowed.
    lab.runtime_models_file.write_text(json.dumps({"models": []}), encoding="utf-8")
    saved = catalog_store.save_catalog(lab, [{"id": "a"}])
    assert isinstance(saved, Path)


def test_models_calls_discovery_for_candidates(monkeypatch, tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    marker = discovery.Candidate("x.gguf", "x", "same folder", 1)
    calls: list[tuple] = []

    def fake_draft(row, catalog_paths=()):
        calls.append((row, tuple(catalog_paths)))
        return [marker]

    monkeypatch.setattr(discovery, "draft_candidates", fake_draft)
    assert models.draft_candidates(lab, {"id": "a"}) == [marker]
    assert calls and calls[0][0] == {"id": "a"}
    assert models.Candidate is discovery.Candidate


def test_run_config_has_one_writer(monkeypatch, tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seen: list[dict] = []
    monkeypatch.setattr(
        runconfig, "build_run_config", lambda row, lab=None, **kw: seen.append(row) or {"id": row["id"]}
    )
    assert models.run_config_for({"id": "one"}, lab) == {"id": "one"}
    assert seen == [{"id": "one"}]


def test_a_cancelled_scan_saves_nothing(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    cancel = threading.Event()
    cancel.set()

    result = models.scan_folder(lab, str(folder), cancel=cancel)
    assert result.cancelled is True
    assert result.added == []
    assert models.load_rows(lab).rows == []
    assert "cancelled" in result.text


def test_a_cached_header_lookup_never_reads(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    assert discovery.cached_header(path) is None
    header = discovery.header_for(str(path))
    assert header.readable
    assert discovery.cached_header(path) is header


def test_the_table_only_asks_the_worker_for_uncached_headers(tmp_path: Path) -> None:
    from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel

    path = write_gguf(tmp_path / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    panel = ModelTablePanel()
    panel.rows = [{"id": "a", "gguf": str(path)}]
    assert panel._missing_headers() == [str(path)]
    discovery.header_for(str(path))
    assert panel._missing_headers() == []


def test_a_missing_row_keeps_its_word_without_a_header(tmp_path: Path) -> None:
    row = {"id": "gone", "gguf": str(tmp_path / "gone.gguf")}
    state = models.quick_state(row)
    assert state is not None and state.word == "missing"
    # A refused arch named by the row is answered the same way.
    alien = write_gguf(tmp_path / "alien.gguf", "llama")
    state = models.quick_state({"id": "alien", "arch": "llama", "gguf": str(alien)})
    assert state is not None and state.word == "not ready"
    assert "four families" in state.reason


def test_the_loop_file_is_listed_and_becomes_a_launcher(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    loop = write_gguf(folder / "Inkling-2-Mini-24L.gguf", "inkling2_loop")

    listed = models.gguf_file(str(loop))
    assert listed is not None and listed.ok, "Setup lists it as the Inkling 2 family"
    # Owner rule 2026-12-07: every variant of a family runs, so the launcher
    # path accepts the loop layout exactly like the 48-slot file.
    as_launcher = models.gguf_file(str(loop), launcher=True)
    assert as_launcher is not None and as_launcher.ok
    assert len(models.scan_folder(lab, str(folder)).added) == 1
