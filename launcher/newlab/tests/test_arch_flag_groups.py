"""The three launcher flag groups and the per-family arch group.

Every launcher has one shared basic set, one shared advanced set, and the
selected family's own arch group.  This pins the four arch groups to the flags
the engine really parses, proves no family sees another's flag, and proves a
set value stays in its own launcher and reaches the run config as environment.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.editor import layout  # noqa: E402
from hyperlab.services import archs, args, flags, runconfig  # noqa: E402

FAMILIES: dict[str, str] = {
    "qwen35moe": "qwen36",
    "flint": "flint",
    "inkling2": "inkling2",
    "qwen4exp": "qwen4",
}

ARCH_GROUPS: dict[str, tuple[str, ...]] = {
    "qwen35moe": ("--cache-bias", "STRATA_SSM_A_SIGN"),
    "flint": (),
    "inkling2": ("--attn-requant", "--loop-bf16"),
    "qwen4exp": (
        "STRATA_QWEN4_PLE",
        "STRATA_QWEN4_QSA",
        "--ple-cache-mb",
        "--qsa-top",
        "--idx-kv",
        "--expert-adapt-every",
        "--expert-hit-target",
        "--expert-half-min",
        "--expert-half-max",
        "--expert-half-step",
        "--expert-admit-margin",
        "--expert-margin",
        "--expert-stage-min-share",
    ),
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


def make_row(arch: str) -> dict:
    row = {
        "id": f"row-{arch}",
        "name": f"Row {arch}",
        "family": FAMILIES[arch],
        "arch": arch,
        "gguf": f"{arch}.gguf",
    }
    args.initialize(row)
    return row


def test_each_family_has_exactly_its_own_arch_group() -> None:
    for arch, expected in ARCH_GROUPS.items():
        assert archs.family_flags(arch) == expected, arch
        drawn = tuple(
            name
            for name in expected
            if flags.flag(name) is not None
            and flags.test_flag_arch(flags.flag(name), arch)
        )
        assert drawn == expected, arch


def test_no_arch_group_shares_a_flag_with_another_family() -> None:
    seen: dict[str, set[str]] = {}
    for arch in ARCH_GROUPS:
        seen[arch] = set(archs.family_flags(arch))
    for arch, names in seen.items():
        for other, other_names in seen.items():
            if other == arch:
                continue
            assert not names & other_names, (arch, other)


def test_the_shared_groups_are_identical_for_all_four() -> None:
    assert flags.BASIC_FLAG_NAMES == {
        "--max-context",
        "--kv",
        "--prompt-batch",
        "--threads",
    }
    tiers = {row.name: row.tier for row in flags.all_rows()}
    assert set(tiers.values()) <= set(flags.PUBLIC_TIERS)
    basic = {name for name, tier in tiers.items() if tier == "basic"}
    advanced = {name for name, tier in tiers.items() if tier == "advanced"}
    arch = {name for name, tier in tiers.items() if tier == "arch"}
    assert basic == set(flags.BASIC_FLAG_NAMES)
    assert not basic & advanced and not basic & arch and not advanced & arch
    # The two shared sets do not move per family; only the arch set does.
    for arch_name, expected in ARCH_GROUPS.items():
        drawn = {
            name
            for name in arch
            if flags.flag(name) is not None
            and flags.test_flag_arch(flags.flag(name), arch_name)
        }
        assert drawn == set(expected), arch_name


def test_the_arch_group_is_headed_with_the_family_name() -> None:
    assert layout.group_title("ARCH", make_row("qwen4exp")) == "Qwen4"
    assert layout.group_title("ARCH", make_row("inkling2")) == "Inkling 2"
    assert layout.group_title("ARCH", make_row("flint")) == "Flint"
    assert layout.group_title("ARCH", make_row("qwen35moe")) == "Qwen3.6"


def test_a_value_set_for_one_family_does_not_leak_into_another() -> None:
    qwen4 = make_row("qwen4exp")
    assert flags.set_flag_value(qwen4, flags.flag("STRATA_QWEN4_QSA"), "3")[0]
    assert flags.set_flag_value(qwen4, flags.flag("STRATA_QWEN4_PLE"), "off")[0]
    assert args.convert_args_to_map(qwen4)["STRATA_QWEN4_QSA"] == "3"

    for arch in ("inkling2", "qwen35moe", "flint"):
        other = make_row(arch)
        mapping = args.convert_args_to_map(other) or {}
        assert "STRATA_QWEN4_QSA" not in mapping, arch
        assert "STRATA_QWEN4_PLE" not in mapping, arch
        qsa = flags.flag("STRATA_QWEN4_QSA")
        assert flags.test_flag_arch(qsa, arch) is False, arch
    assert flags.test_flag_arch(flags.flag("STRATA_QWEN4_QSA"), "qwen4exp") is True


def test_the_qwen4_run_config_carries_its_arch_flags_only(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    row = make_row("qwen4exp")
    assert flags.set_flag_value(row, flags.flag("STRATA_QWEN4_QSA"), "2")[0]
    assert flags.set_flag_value(row, flags.flag("STRATA_QWEN4_PLE"), "off")[0]

    cfg = runconfig.build_run_config(row, lab)
    assert cfg["env"]["STRATA_QWEN4_QSA"] == "2"
    assert cfg["env"]["STRATA_QWEN4_PLE"] == "0"
    assert "--attn-requant" not in cfg["args"]
    assert "--loop-bf16" not in cfg["args"]
    # A reasoning loop ends the turn; Qwen4 turns the server's recovery on.
    assert cfg["reasoning_loop_recovery"] == "recover"
    # An environment flag is never written on the engine command line.
    assert not [token for token in cfg["args"] if token.startswith("STRATA_")]


def test_every_family_turns_reasoning_recovery_on(tmp_path: Path) -> None:
    """A repeated passage is not a Qwen4-only failure: every reasoning family gets the recovery."""
    lab = make_lab(tmp_path)
    for arch in ("qwen35moe", "flint", "inkling2"):
        cfg = runconfig.build_run_config(make_row(arch), lab)
        assert cfg["reasoning_loop_recovery"] == "recover", arch


def test_an_empty_value_returns_an_arch_env_row_to_the_engine_default() -> None:
    row = make_row("qwen4exp")
    assert flags.set_flag_value(row, flags.flag("STRATA_QWEN4_QSA"), "3")[0]
    assert flags.set_flag_value(row, flags.flag("STRATA_QWEN4_QSA"), "")[0]
    assert "STRATA_QWEN4_QSA" not in (args.convert_args_to_map(row) or {})


def test_the_qwen4_group_is_exactly_its_two_switches_and_two_knobs() -> None:
    expected = ARCH_GROUPS["qwen4exp"]
    assert archs.family_flags("qwen4exp") == expected
    # No other family's flag may appear in the Qwen4 group, and each Qwen4
    # flag must refuse every other arch.
    for other in ("qwen35moe", "inkling2", "flint"):
        for name in ARCH_GROUPS[other]:
            assert name not in expected, (other, name)
            assert flags.test_flag_arch(flags.flag(name), "qwen4exp") is False
    for name in expected:
        row_flag = flags.flag(name)
        assert row_flag is not None, name
        assert flags.test_flag_arch(row_flag, "qwen4exp") is True, name
        for other in ("qwen35moe", "inkling2", "flint"):
            assert flags.test_flag_arch(row_flag, other) is False, (name, other)
    for name in ("--ple-cache-mb", "--qsa-top"):
        row_flag = flags.flag(name)
        assert row_flag is not None
        assert row_flag.kind == "number" and row_flag.arch_flags and not row_flag.env
    assert flags.flag("--qsa-top").maximum == 512


def test_the_qwen4_knobs_write_as_flags_and_an_empty_value_emits_nothing() -> None:
    row = make_row("qwen4exp")
    assert flags.set_flag_value(row, flags.flag("--ple-cache-mb"), "512")[0]
    assert flags.set_flag_value(row, flags.flag("--qsa-top"), "128")[0]
    engine = args.model_engine_args(row)
    assert "--ple-cache-mb" in engine and "512" in engine
    assert "--qsa-top" in engine and "128" in engine
    # The engine refusal range is enforced, not just described.
    assert flags.set_flag_value(row, flags.flag("--qsa-top"), "513")[0] is False

    for name in ("--ple-cache-mb", "--qsa-top"):
        assert flags.set_flag_value(row, flags.flag(name), "")[0]
    settled = args.model_engine_args(row)
    assert "--ple-cache-mb" not in settled
    assert "--qsa-top" not in settled


def test_the_qwen4_mtp_drafter_is_ready_and_asks_two_tokens() -> None:
    row = archs.arch_row("qwen4exp")
    assert row is not None
    assert row.mtp is True
    assert row.mtp_ready is True
    assert row.mtp_guesses == "2"
    assert "MTP" in archs.blurb("qwen4")
    ok, why = flags.availability(make_row("qwen4exp"), flags.flag("--mtp"))
    assert ok, why

