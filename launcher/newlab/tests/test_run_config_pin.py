"""A run config emits a pin flag only for a custom mask, never for auto.

``auto`` leaves affinity alone: the engine keeps the processor mask the system
or Process Lasso already set, so the run carries neither ``--cpu-cores`` nor
``--cpu-threads``.  A custom launcher emits one logical mask as
``--cpu-threads`` and resolves it at write time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import args, models, pin_selection, runconfig  # noqa: E402


def make_lab(tmp_path: Path, settings: dict | None = None) -> SimpleNamespace:
    path = tmp_path / "settings.json"
    if settings is not None:
        path.write_text(json.dumps(settings), encoding="utf-8")
    return SimpleNamespace(
        dev_root=tmp_path / "dev",
        run_dir=tmp_path / "run",
        logs_dir=tmp_path / "logs",
        packs_dir=tmp_path / "packs",
        settings_file=path,
        engine_file=tmp_path / "build" / "hyper.exe",
    )


def make_row(pin: object | None = None) -> dict:
    row = {
        "id": "pin-test",
        "name": "Pin test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": "pin.gguf",
    }
    args.initialize(row)
    if pin is not None:
        row["pin"] = pin
    else:
        row["pin"] = "auto"
    return row


def mask_of(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    index = argv.index(flag)
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def test_auto_launcher_emits_neither_pin_flag(tmp_path: Path) -> None:
    # A Settings mask is present to prove auto ignores it: Process Lasso owns
    # the affinity, so the run must say nothing about processors.
    lab = make_lab(tmp_path, {"pin": {"kind": "custom", "logical": [4, 6, 8]}})
    row = make_row("auto")

    argv = runconfig.build_run_config(row, lab)["args"]

    assert "--cpu-threads" not in argv
    assert "--cpu-cores" not in argv


def test_a_custom_launcher_emits_cpu_threads_and_never_cpu_cores(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path, {"pin": {"kind": "custom", "logical": [4, 6, 8]}})
    row = make_row("10,12")
    # A stale core-list pin left in the map must not reach the engine.
    args.set_model_arg_value(row, "--cpu-cores", "2,3")

    argv = runconfig.build_run_config(row, lab)["args"]

    assert "--cpu-cores" not in argv
    assert mask_of(argv, "--cpu-threads") == "10,12"
    # ``--threads`` stays the worker count, not the mask size.
    assert args.convert_args_to_map(row)["--threads"] == "auto"
    assert mask_of(argv, "--threads") == "auto"


def test_changing_settings_changes_the_next_custom_run_config(tmp_path: Path) -> None:
    # A custom launcher with no mask of its own follows the Settings mask.
    lab = make_lab(tmp_path, {"pin": {"kind": "custom", "logical": [2, 4]}})
    row = make_row({"kind": "custom", "logical": []})
    assert mask_of(runconfig.build_run_config(row, lab)["args"], "--cpu-threads") == "2,4"

    lab.settings_file.write_text(
        json.dumps({"pin": {"kind": "custom", "logical": [8, 10, 12]}}),
        encoding="utf-8",
    )
    assert (
        mask_of(runconfig.build_run_config(row, lab)["args"], "--cpu-threads")
        == "8,10,12"
    )


def test_the_shipped_launchers_are_auto() -> None:
    shipped = NEWLAB_DIR.parent / "presets.json"
    rows = json.loads(shipped.read_text(encoding="utf-8"))
    assert rows
    for preset in rows:
        assert preset["fields"].get("pin") == "auto", preset.get("family")


def test_a_new_launcher_defaults_to_auto() -> None:
    family = models.FAMILIES[0]
    assert models.family_defaults(family).get("pin") == "auto"
    assert pin_selection.selection_from_json("auto").is_auto


def test_the_phase_swap_fields_start_empty_and_write_no_flag(tmp_path: Path) -> None:
    # Empty is the engine's default ("the cache is left as it is"); an int 0
    # becomes the string "0", which arg_value counts as set, and a blank
    # launcher would emit --phase-swap 0,0 instead.
    family = next(item for item in models.FAMILIES if item.key == "qwen4")
    defaults = models.family_defaults(family)
    assert defaults["phase_prefill"] == ""
    assert defaults["phase_decode"] == ""

    row = make_row("auto")
    row["phase_prefill"] = defaults["phase_prefill"]
    row["phase_decode"] = defaults["phase_decode"]
    args.sync_fields_to_args(row)
    argv = runconfig.build_run_config(row, make_lab(tmp_path))["args"]
    assert "--phase-swap" not in argv
