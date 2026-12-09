"""The Qwen4 speed arms: registry rows, editor labels, arch group and export.

The four MTP pick knobs are CLI numbers the engine parses; the eleven arms are
environment rows the engine reads at load.  Every row is Qwen4's alone, is
labelled in the editor, sits in the Qwen4 arch group, and a preset that sets an
environment row reaches the run config's ``env`` as ``1`` on and ``0`` off.
The draft ceiling is capped at 3 exactly as the engine refuses above it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.editor import layout  # noqa: E402
from hyperlab.services import archs, args, flags, presets, runconfig  # noqa: E402

OTHER_ARCHES = ("qwen35moe", "flint", "inkling2")

#: name -> (default, minimum, maximum).  The default is the engine's compiled value.
CLI_ROWS: dict[str, tuple[str, float, float]] = {
    "--mtp-min-p": ("0.05", 0, 1),
    "--mtp-top-p": ("0.95", 0, 1),
    "--mtp-temperature": ("0.7", 0, 4),
    "--mtp-max-depth": ("3", 1, 3),
}

#: The switch arms; all default on, as the engine's compiled default.
ENV_SWITCHES: tuple[str, ...] = (
    "HYPER_QWEN4_DOORBELL",
    "HYPER_QWEN4_SEL_ASYNC",
    "HYPER_QWEN4_CPU_POST",
    "HYPER_QWEN4_CACHE_DECAY",
    "HYPER_QWEN4_HEAD_SUBSET",
    "HYPER_QWEN4_PLE_SPLIT",
    "HYPER_QWEN4_PLE_LATENCY",
    "HYPER_QWEN4_KEEPWARM",
    "HYPER_QWEN4_CACHE_FLOOR",
    "HYPER_QWEN4_PHASE_WARM",
    "HYPER_QWEN4_KV_ASYNC",
    "HYPER_QWEN4_PREFILL_STAGE",
    "HYPER_QWEN4_PREFILL_ROOM",
    "HYPER_QWEN4_CPU_PIPE",
    "HYPER_QWEN4_RING_GUARD",
    "HYPER_QWEN4_ADAPT_WINDOW",
)

ENV_NUMBERS: dict[str, tuple[str, int, int]] = {
    "HYPER_QWEN4_DRAFT_MAX": ("3", 1, 3),
}


def make_lab(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        dev_root=tmp_path / "dev",
        run_dir=tmp_path / "run",
        logs_dir=tmp_path / "logs",
        packs_dir=tmp_path / "packs",
        settings_file=tmp_path / "settings.json",
        engine_file=tmp_path / "build" / "hyper.exe",
    )


def make_row() -> dict:
    row = {
        "id": "row-qwen4exp",
        "name": "Row qwen4exp",
        "family": "qwen4",
        "arch": "qwen4exp",
        "gguf": "qwen4exp.gguf",
    }
    args.initialize(row)
    return row


def test_every_new_row_is_in_the_registry_with_its_default() -> None:
    for name, (default, minimum, maximum) in CLI_ROWS.items():
        flag_row = flags.flag(name)
        assert flag_row is not None, name
        assert flag_row.kind == "number" and not flag_row.env, name
        assert flag_row.default == default, (name, flag_row.default)
        assert flag_row.minimum == minimum and flag_row.maximum == maximum, name
    for name in ENV_SWITCHES:
        flag_row = flags.flag(name)
        assert flag_row is not None, name
        assert flag_row.env is True and flag_row.kind == "switch", name
        # The engine's compiled default is on; the row must agree.
        assert flag_row.default == "on", (name, flag_row.default)
        assert flag_row.row_set is True, name
    for name, (default, minimum, maximum) in ENV_NUMBERS.items():
        flag_row = flags.flag(name)
        assert flag_row is not None, name
        assert flag_row.env is True and flag_row.kind == "number", name
        assert flag_row.row_set is True, name
        assert flag_row.default == default, (name, flag_row.default)
        assert flag_row.minimum == minimum and flag_row.maximum == maximum, name


def test_every_new_row_has_an_editor_label() -> None:
    for name in (*CLI_ROWS, *ENV_SWITCHES, *ENV_NUMBERS):
        label = layout.flag_label(name)
        assert label and label != name, (name, label)
        assert len(label) <= layout.LABEL_WIDTH_MAX, (name, label)


def test_every_new_row_is_in_the_qwen4_arch_group_only() -> None:
    group = set(archs.family_flags("qwen4exp"))
    for name in (*CLI_ROWS, *ENV_SWITCHES, *ENV_NUMBERS):
        assert name in group, name
        assert "qwen4exp" in archs.flag_archs("qwen4exp", name), name
        assert name in layout.FLAG_GROUP, name
        assert layout.flag_group(name) == "ARCH", name
        flag_row = flags.flag(name)
        assert flags.test_flag_arch(flag_row, "qwen4exp") is True, name
        for other in OTHER_ARCHES:
            assert flags.test_flag_arch(flag_row, other) is False, (name, other)


def test_every_mtp_knob_has_a_field_map_and_a_seed() -> None:
    for name in CLI_ROWS:
        flag_row = flags.flag(name)
        assert name in args.ARG_FIELD_PAIRS, name
        assert args.ARG_FIELD_PAIRS[name] == flag_row.field, name
        assert args._TEMPLATE_FIELDS[flag_row.field] == name, name
    # A fresh Qwen4 launcher carries the row empty: "-" is the engine's own
    # compiled value, so a bare run and the lab agree.
    mapping = args.new_model_flags("qwen4exp", template={})
    for name in CLI_ROWS:
        assert name in mapping, name
        assert mapping[name] == "", (name, mapping.get(name))
    # A value the editor sets reaches the engine command line unchanged.
    row = make_row()
    for name, (default, _low, _high) in CLI_ROWS.items():
        assert flags.set_flag_value(row, flags.flag(name), default)[0], name
    argv = args.model_engine_args(row)
    for name, (default, _low, _high) in CLI_ROWS.items():
        assert argv[argv.index(name) + 1] == default, (name, argv)


def test_a_fresh_qwen4_launcher_already_exports_the_arms_as_one(tmp_path: Path) -> None:
    # The UI shows "on" from the default, so the map must carry "on" too: this
    # is what keeps the lab and a bare run on the same engine default.
    row = make_row()
    env = runconfig.build_run_config(row, make_lab(tmp_path))["env"]
    for name in ENV_SWITCHES:
        assert env.get(name) == "1", (name, env.get(name))
    assert env.get("HYPER_QWEN4_DRAFT_MAX") == "3"
    # No other family inherits a Qwen4 arm.
    other = {
        "id": "row-qwen35moe",
        "name": "Row qwen35moe",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": "qwen35moe.gguf",
    }
    args.initialize(other)
    other_env = runconfig.build_run_config(other, make_lab(tmp_path))["env"]
    for name in (*ENV_SWITCHES, "HYPER_QWEN4_DRAFT_MAX"):
        assert name not in other_env, name


def test_a_preset_writes_the_env_key_as_one_or_zero(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    # On: every switch leaves the row as "on" and the config writes 1.
    row = make_row()
    preset = {
        "family": "qwen4",
        "name": "arms on",
        "fields": {name: "on" for name in ENV_SWITCHES}
        | {"HYPER_QWEN4_DRAFT_MAX": 3},
    }
    presets.apply_preset(row, preset)
    env = runconfig.build_run_config(row, lab)["env"]
    for name in ENV_SWITCHES:
        assert env.get(name) == "1", (name, env.get(name))
    assert env.get("HYPER_QWEN4_DRAFT_MAX") == "3"

    # Off: the same rows say "off" and the config writes 0, never unset.
    row = make_row()
    preset = {
        "family": "qwen4",
        "name": "arms off",
        "fields": {name: "off" for name in ENV_SWITCHES}
        | {"HYPER_QWEN4_DRAFT_MAX": 1},
    }
    presets.apply_preset(row, preset)
    env = runconfig.build_run_config(row, lab)["env"]
    for name in ENV_SWITCHES:
        assert env.get(name) == "0", (name, env.get(name))
    assert env.get("HYPER_QWEN4_DRAFT_MAX") == "1"


def test_the_draft_ceiling_clamps_to_one_through_three() -> None:
    row = make_row()
    depth = flags.flag("--mtp-max-depth")
    assert flags.set_flag_value(row, depth, "4")[0] is False
    assert flags.set_flag_value(row, depth, "0")[0] is False
    assert flags.set_flag_value(row, depth, "1")[0] is True
    assert flags.set_flag_value(row, depth, "3")[0] is True
    # A step past the ceiling is refused, so the value stays at 3.
    assert flags.step_flag(row, depth, 1) is False
    assert flags.flag_value(row, depth) == "3"

    # The environment ceiling uses the same cap fields.
    ceiling = flags.flag("HYPER_QWEN4_DRAFT_MAX")
    assert flags.set_flag_value(row, ceiling, "4")[0] is False
    assert flags.set_flag_value(row, ceiling, "0")[0] is False
    assert flags.set_flag_value(row, ceiling, "2")[0] is True
    assert args.convert_args_to_map(row)["HYPER_QWEN4_DRAFT_MAX"] == "2"
