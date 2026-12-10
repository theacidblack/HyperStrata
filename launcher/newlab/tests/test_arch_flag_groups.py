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
from hyperlab.services import archs, args, flags, presets, runconfig  # noqa: E402

FAMILIES: dict[str, str] = {
    "qwen35moe": "qwen36",
    "flint": "flint",
    "inkling2": "inkling2",
    "qwen4exp": "qwen4",
}

ARCH_GROUPS: dict[str, tuple[str, ...]] = {
    "qwen35moe": ("--cache-bias", "HYPER_SSM_A_SIGN"),
    "flint": (),
    "inkling2": ("--attn-requant", "--loop-bf16"),
    "qwen4exp": (
        "HYPER_QWEN4_PLE",
        "HYPER_QWEN4_QSA",
        "--ple-cache-mb",
        "--qsa-top",
        "--idx-kv",
        "--mtp-min-p",
        "--mtp-top-p",
        "--mtp-temperature",
        "--mtp-max-depth",
        "--expert-adapt-every",
        "--expert-hit-target",
        "--expert-half-min",
        "--expert-half-max",
        "--expert-half-step",
        "--expert-admit-margin",
        "--expert-margin",
        "--expert-stage-min-share",
        "HYPER_QWEN4_DOORBELL",
        "HYPER_QWEN4_SEL_ASYNC",
        "HYPER_QWEN4_CPU_POST",
        "HYPER_QWEN4_CACHE_DECAY",
        "HYPER_QWEN4_HEAD_SUBSET",
        "HYPER_QWEN4_PLE_SPLIT",
        "HYPER_QWEN4_PLE_LATENCY",
        "HYPER_PLE_RAM",
        "HYPER_QWEN4_KEEPWARM",
        "HYPER_QWEN4_CACHE_FLOOR",
        "HYPER_QWEN4_PHASE_WARM",
        "HYPER_QWEN4_KV_ASYNC",
        "HYPER_QWEN4_PREFILL_STAGE",
        "HYPER_QWEN4_PREFILL_ROOM",
        "HYPER_QWEN4_CPU_PIPE",
        "HYPER_QWEN4_RING_GUARD",
        "HYPER_QWEN4_MIXED_ROUTE",
        "HYPER_QWEN4_DEVICE_ROUTE",
        "HYPER_QWEN4_MISS_PROMOTE",
        "HYPER_QWEN4_STEP_DRAIN",
        "HYPER_QWEN4_ATTN_FAST",
        "HYPER_QWEN4_HOST_PATH",
        "HYPER_QWEN4_CPU_DOWN",
        "HYPER_QWEN4_ADAPT_WINDOW",
        "HYPER_QWEN4_DRAFT_MAX",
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
    assert flags.set_flag_value(qwen4, flags.flag("HYPER_QWEN4_QSA"), "3")[0]
    assert flags.set_flag_value(qwen4, flags.flag("HYPER_QWEN4_PLE"), "off")[0]
    assert args.convert_args_to_map(qwen4)["HYPER_QWEN4_QSA"] == "3"

    for arch in ("inkling2", "qwen35moe", "flint"):
        other = make_row(arch)
        mapping = args.convert_args_to_map(other) or {}
        assert "HYPER_QWEN4_QSA" not in mapping, arch
        assert "HYPER_QWEN4_PLE" not in mapping, arch
        qsa = flags.flag("HYPER_QWEN4_QSA")
        assert flags.test_flag_arch(qsa, arch) is False, arch
    assert flags.test_flag_arch(flags.flag("HYPER_QWEN4_QSA"), "qwen4exp") is True


def test_the_qwen4_run_config_carries_its_arch_flags_only(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    row = make_row("qwen4exp")
    assert flags.set_flag_value(row, flags.flag("HYPER_QWEN4_QSA"), "2")[0]
    assert flags.set_flag_value(row, flags.flag("HYPER_QWEN4_PLE"), "off")[0]

    cfg = runconfig.build_run_config(row, lab)
    assert cfg["env"]["HYPER_QWEN4_QSA"] == "2"
    assert cfg["env"]["HYPER_QWEN4_PLE"] == "0"
    assert "--attn-requant" not in cfg["args"]
    assert "--loop-bf16" not in cfg["args"]
    # A reasoning loop ends the turn; Qwen4 turns the server's recovery on.
    assert cfg["reasoning_loop_recovery"] == "recover"
    # An environment flag is never written on the engine command line.
    assert not [token for token in cfg["args"] if token.startswith("HYPER_")]


def test_the_shipped_qwen4_preset_carries_the_live_system(tmp_path: Path) -> None:
    """The preset an owner applies ships engine defaults, no measured-slower pins.

    The brain is on by owner order (2026-12-10, a main feature) and its launcher
    row's default is on, so the preset needs no HYPER_BRAIN pin either way: the
    row is off only when the owner sets it.  The record is kept: in a five-default
    bundle the brain measured 38.8 -> 26.2 t/s, and the isolated same-binary
    re-ask is owed (F1 record-truth fix, adaptive-systems-audit). The KV tier and
    the expert sizing stay the solver's (engine defaults: host KV auto on).
    """
    shipped = Path(__file__).resolve().parents[2] / "presets.json"
    entries, _note = presets.read_presets(shipped)
    preset = next(entry for entry in entries if entry.get("family") == "qwen4")
    row = make_row("qwen4exp")
    presets.apply_preset(row, preset)

    cfg = runconfig.build_run_config(row, make_lab(tmp_path))
    env = cfg["env"]
    assert "HYPER_BRAIN" not in env
    assert "HYPER_SCHEDULE" not in env
    assert cfg["sampling"]["presence_penalty"] == 1.5
    # The KV and the expert sizing stay the solver's: owner order 2026-12-09 is an
    # offloaded KV with the attention working set in VRAM, not a hand-set tier.
    assert "HYPER_AUTOTUNE_EXPERTS" not in env
    assert "HYPER_KV_HOST" not in env
    argv = cfg["args"]
    # The pool is not capped: auto writes no --ram-experts-mib so the engine
    # sizes it from free RAM.  The 512 MiB buffer is an env var, not a flag, and
    # is written because it differs from the engine default of 1024.
    assert "--ram-experts-mib" not in argv
    assert "--ram-margin-mib" not in argv
    assert cfg["env"]["HYPER_RAM_MARGIN_MIB"] == "512"
    # The PLE row cache stays at the engine default (608 MiB): the 17k prompt
    # touches ~190k rows and the 608 MiB cache holds 8M, so its misses are first
    # touch, not capacity.  A bigger cache buys nothing and costs the pool.
    assert "--ple-cache-mb" not in argv


def test_every_family_turns_reasoning_recovery_on(tmp_path: Path) -> None:
    """A repeated passage is not a Qwen4-only failure: every reasoning family gets the recovery."""
    lab = make_lab(tmp_path)
    for arch in ("qwen35moe", "flint", "inkling2"):
        cfg = runconfig.build_run_config(make_row(arch), lab)
        assert cfg["reasoning_loop_recovery"] == "recover", arch


def test_an_empty_value_returns_an_arch_env_row_to_the_engine_default() -> None:
    row = make_row("qwen4exp")
    assert flags.set_flag_value(row, flags.flag("HYPER_QWEN4_QSA"), "3")[0]
    assert flags.set_flag_value(row, flags.flag("HYPER_QWEN4_QSA"), "")[0]
    assert "HYPER_QWEN4_QSA" not in (args.convert_args_to_map(row) or {})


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


def test_the_qwen4_mtp_drafter_is_ready_and_asks_auto() -> None:
    row = archs.arch_row("qwen4exp")
    assert row is not None
    assert row.mtp is True
    assert row.mtp_ready is True
    # The gearbox: one to seven guesses, picked every pass from the measured keep rate.
    assert row.mtp_guesses == "auto"
    assert "MTP" in archs.blurb("qwen4")
    ok, why = flags.availability(make_row("qwen4exp"), flags.flag("--mtp"))
    assert ok, why


def test_the_ram_pool_is_auto_and_the_buffer_is_written(tmp_path: Path) -> None:
    """An empty ram_experts emits no cap; the buffer is 512 unless it is the default.

    The expert RAM pool follows free RAM: --ram-experts-mib is written only for a
    pinned value, so an empty field sizes the pool itself.  The buffer is an env var,
    not a flag (the engine has no --ram-margin-mib parser): written for 256 and 512,
    elided for 1024 because that is the engine default.
    """
    lab = make_lab(tmp_path)
    for ram_margin, expected in ((512, "512"), (256, "256"), (1024, None)):
        row = make_row("qwen4exp")
        row["ram_experts"] = ""
        row["ram_margin"] = ram_margin
        cfg = runconfig.build_run_config(row, lab)
        argv, env = cfg["args"], cfg["env"]
        assert "--ram-experts-mib" not in argv, ram_margin
        assert "--ram-margin-mib" not in argv, ram_margin
        if expected is None:
            assert "HYPER_RAM_MARGIN_MIB" not in env, ram_margin
        else:
            assert env["HYPER_RAM_MARGIN_MIB"] == expected, ram_margin


def test_the_sequence_ladder_writes_concurrency_and_one_writes_nothing(tmp_path: Path) -> None:
    """1 keeps the default run flag-free; N > 1 writes --concurrency N.

    --batch counts the *extra* sequences, so the owner's worker count is written as
    --concurrency N.  The ladder 1/2/3/4/6/8 becomes no flag, then --concurrency
    2/3/4/6/8.  1 must stay bit-identical to today's run.
    """
    lab = make_lab(tmp_path)
    for sequences, expected in ((1, None), (4, "4"), (8, "8")):
        row = make_row("qwen35moe")
        row["sequences"] = sequences
        argv = runconfig.build_run_config(row, lab)["args"]
        if expected is None:
            assert "--concurrency" not in argv, sequences
        else:
            assert argv[argv.index("--concurrency") + 1] == expected, sequences


def test_a_qwen4_launcher_names_the_runner_count_as_parallel() -> None:
    """The preset path writes --parallel 1..8, never the legacy --batch default.

    The row's sequences ladder is the runner count itself; the engine's --parallel
    N sets that count (--batch N would be N+1 runners).  One runner is written
    explicitly as --parallel 1, the preset default stops emitting --batch, an
    explicit --batch/--slots in the args map is the owner's own value and wins,
    and --prompt-batch (the prefill chunk) is never touched.
    """
    row = make_row("qwen4exp")
    argv = args.model_engine_args(row)
    assert "--batch" not in argv, argv
    assert argv[argv.index("--parallel") + 1] == "1", argv
    assert argv[argv.index("--prompt-batch") + 1] == "1024", argv

    for sequences, expected in ((2, "2"), (4, "4"), (8, "8"), (12, "8")):
        row = make_row("qwen4exp")
        row["sequences"] = sequences
        argv = args.model_engine_args(row)
        assert "--batch" not in argv, (sequences, argv)
        assert argv[argv.index("--parallel") + 1] == expected, (sequences, argv)

    # The owner's own --batch in the args map wins: no --parallel is written.
    row = make_row("qwen4exp")
    args.set_model_arg_value(row, "--batch", "3")
    argv = args.model_engine_args(row)
    assert "--parallel" not in argv, argv
    assert argv[argv.index("--batch") + 1] == "3", argv

    # An explicit --slots wins the same way.
    row = make_row("qwen4exp")
    args.set_model_arg_value(row, "--slots", "2")
    argv = args.model_engine_args(row)
    assert "--parallel" not in argv, argv
    assert argv[argv.index("--slots") + 1] == "2", argv


def test_a_qwen4_run_config_names_the_runner_count_once(tmp_path: Path) -> None:
    """Qwen4 gets --parallel from args.py and no --concurrency on top of it.

    runconfig used to append --concurrency N from the same sequences ladder, so
    the engine saw both flags.  The count is named once: --parallel for qwen4exp
    (args.model_engine_args), --concurrency for every other arch, whose parsers
    have no --parallel (flint main.cpp:2359, inkling2:2363, qwen35:2354).
    """
    lab = make_lab(tmp_path)
    row = make_row("qwen4exp")
    row["sequences"] = 4
    argv = runconfig.build_run_config(row, lab)["args"]
    assert "--concurrency" not in argv, argv
    assert argv.count("--parallel") == 1, argv
    assert argv[argv.index("--parallel") + 1] == "4", argv

    for arch in ("qwen35moe", "flint", "inkling2"):
        other = make_row(arch)
        other["sequences"] = 4
        argv = runconfig.build_run_config(other, lab)["args"]
        assert "--parallel" not in argv, (arch, argv)
        assert argv.count("--concurrency") == 1, (arch, argv)
        assert argv[argv.index("--concurrency") + 1] == "4", (arch, argv)


def test_the_kv_slab_writes_only_when_it_differs_from_the_default(tmp_path: Path) -> None:
    """256 MiB is the engine default and writes no flag; 512 writes --kv-slab-mib 512.

    The slab is the second Concurrency field and is independent of the worker
    count, so both are checked at one runner and at three.
    """
    lab = make_lab(tmp_path)
    for sequences in (1, 3):
        for kv_slab, expected in ((0, None), (512, "512")):
            row = make_row("qwen35moe")
            row["sequences"] = sequences
            row["kv_slab"] = kv_slab
            argv = runconfig.build_run_config(row, lab)["args"]
            if expected is None:
                assert "--kv-slab-mib" not in argv, (sequences, kv_slab)
            else:
                assert argv[argv.index("--kv-slab-mib") + 1] == expected, (sequences, kv_slab)
            if sequences > 1:
                assert argv[argv.index("--concurrency") + 1] == str(sequences), sequences
            else:
                assert "--concurrency" not in argv, sequences


def test_the_brain_row_defaults_on() -> None:
    """HYPER_BRAIN is on by owner order 2026-12-10 (a main feature), so the launcher row says on.

    The recorded harm is not erased: in a five-default bundle the brain measured
    38.8 -> 26.2 t/s, and the isolated same-binary re-ask is owed (F1 record-truth
    fix, adaptive-systems-audit).  The row's default must follow the binary's
    compiled default (`default_brain` prints on), never the old off.
    """
    row = flags.flag("HYPER_BRAIN")
    assert row is not None, "the launcher still has a HYPER_BRAIN row"
    assert row.default == "on", row.default
    doc = (NEWLAB_DIR / "hyperlab" / "services" / "flag_docs.py").read_text(encoding="utf-8")
    assert '"HYPER_BRAIN": _env(' in doc
    assert 'standard="on"' in doc.split('"HYPER_BRAIN": _env(', 1)[1].split("),", 1)[0]


