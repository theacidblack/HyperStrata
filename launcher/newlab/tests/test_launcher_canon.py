"""The canonical launcher per arch, pinned.

`dev/docs/LAUNCHERS.md` names the tuning every launcher the lab creates must carry, and says
the lab's self-test fails when a created launcher drifts off it.  This is that test.

Two sources are checked: the arch row plus the flag defaults (what a run config gets when no
preset is read), and the shipped `launcher/presets.json` that `new_model_flags()` lays over it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
LAUNCHER_DIR = NEWLAB_DIR.parent
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import args, presets  # noqa: E402

# dev/docs/LAUNCHERS.md, "Canonical launcher per arch".
CANON: dict[str, dict[str, str]] = {
    "qwen35moe": {
        "--max-context": "131072",
        "--kv": "q4_0",
        "--kv-rotate": "on",
        "--prompt-batch": "1024",
        "--window": "8",
        "--draft": "off",
        "--mtp": "on",
        "--mtp-guesses": "3",
        "--ngram": "on",
        "--ngram-guesses": "7",
        "--ngram-match": "2",
        "--tail-skip": "2",
        "--expert-policy": "classic",
        "--ram-experts-mib": "",
    },
    "flint": {
        "--max-context": "131072",
        "--kv": "q4_0",
        "--kv-rotate": "on",
        "--prompt-batch": "1024",
        "--window": "1",
        "--draft": "off",
        "--mtp": "off",
        "--mtp-guesses": "3",
        "--ngram": "on",
        "--ngram-guesses": "7",
        "--ngram-match": "0",
        "--tail-skip": "2",
        "--expert-policy": "classic",
        "--ram-experts-mib": "",
    },
    "inkling2": {
        "--max-context": "131072",
        "--kv": "q4_0",
        "--kv-rotate": "on",
        "--prompt-batch": "1024",
        "--window": "1",
        "--draft": "off",
        "--mtp": "off",
        "--mtp-guesses": "3",
        "--ngram": "on",
        "--ngram-guesses": "7",
        "--ngram-match": "2",
        "--tail-skip": "2",
        "--expert-policy": "classic",
        "--attn-requant": "q5_0",
        "--loop-bf16": "on",
        "--vram-reserve-mib": "1536",
    },
    "qwen4exp": {
        "--max-context": "131072",
        "--kv": "q4_0",
        "--kv-rotate": "on",
        "--prompt-batch": "1024",
        "--window": "8",
        "--draft": "off",
        "--mtp": "on",
        "--mtp-guesses": "auto",
        "--ngram": "on",
        "--ngram-guesses": "auto",
        "--ngram-match": "2",
        "--tail-skip": "2",
        "--expert-policy": "adaptive",
        "--expert-admit": "v2",
        "--expert-stage-mib": "128",
        "--expert-adapt-every": "64",
        "--expert-hit-target": "85",
        # Owner order 2026-12-09: the live system ships on.  The RAM pool is what
        # the conductor drives, so a created Qwen4 launcher carries one.  Empty is
        # the engine's auto sizing (free RAM less the margin buffer), which is what
        # the shipped row does; a fixed 12288 pinned one machine's free RAM.
        "--ram-experts-mib": "",
    },
}


def test_every_arch_row_carries_the_canon() -> None:
    for arch, canon in CANON.items():
        mapping = args.new_model_flags(arch, template={})
        for flag, value in canon.items():
            assert mapping.get(flag) == value, (arch, flag, mapping.get(flag), value)


def test_the_shipped_preset_agrees_with_the_canon() -> None:
    rows = json.loads((LAUNCHER_DIR / "presets.json").read_text(encoding="utf-8"))
    # The Qwen4 concurrency rows (Qwen4 131k conc3, Qwen4 256k conc1..4) are extra
    # arms of the same family; the canon check reads the one base row per family.
    by_family = {
        str(row.get("family")): row.get("fields", {})
        for row in rows
        if "conc" not in str(row.get("name", ""))
    }
    for arch, canon in CANON.items():
        family = {
            "qwen35moe": "qwen36",
            "flint": "flint",
            "inkling2": "inkling2",
            "qwen4exp": "qwen4",
        }[arch]
        fields = by_family[family]
        assert fields["ctx"] == 131072, family
        assert fields["kv"] == "q4_0", family
        assert fields["kv_rotate"] is True, family
        if family == "qwen4":
            # The QSA indexer cache storage: q4_0 is the engine's default; q8_0 and f16 are
            # opt-in and cost more VRAM.
            assert fields["idx_kv"] == "q4_0", family
            # Thinking profile at temp 1.0 carries the card's presence penalty 1.5: the
            # anti-repetition term must reach the engine (owner order 2026-12-10, shipped
            # defaults reset; presence 0.0 loops with no recovery).
            assert fields["temp"] == 1.0, family
            assert fields["top_p"] == 0.95, family
            assert fields["top_k"] == 20, family
            assert fields["min_p"] == 0.0, family
            assert fields["presence"] == 1.5, family
        # Unsloth's own recommended settings per model (checked 2026-12-06): Qwen3.6 thinking
        # precise coding 0.6/0.95/20, Flint 1.0/0.95/20, Inkling 2 1.0/1.0/0 (top_k off),
        # Qwen4 thinking 1.0/0.95/20.
        assert (fields["temp"], fields["top_p"], fields["top_k"]) == {
            "qwen36": (0.6, 0.95, 20),
            "flint": (1.0, 0.95, 20),
            "inkling2": (1.0, 1.0, 0),
            "qwen4": (1.0, 0.95, 20),
        }[family], family
        assert fields["batch"] == 1024, family
        assert str(fields["window"]) == canon["--window"], family
        assert fields["draft"] is (canon["--draft"] == "on"), family
        assert fields["mtp"] is (canon["--mtp"] == "on"), family
        assert fields["ngram"] is (canon["--ngram"] == "on"), family
        assert str(fields["mtp_guesses"]) == canon["--mtp-guesses"], family
        assert str(fields["ngram_guesses"]) == canon["--ngram-guesses"], family
        assert str(fields["ngram_match"]) == canon["--ngram-match"], family
        assert fields["tail_skip"] == 2, family
        assert fields["swaps"] == -1, family   # -1: no pin, the engine's derived bound
        # Qwen3.6 ships the 6-thread fast point (record run 2026-12-10);
        # the other families keep the engine's own auto count.
        assert fields["threads"] == ("6" if family == "qwen36" else "auto"), family
        assert fields.get("expert_policy", "classic") == canon["--expert-policy"], family
        assert fields.get("expert_admit", "") == canon.get("--expert-admit", ""), family
        if "--expert-hit-target" in canon:
            # The live system steers to the owner's 80-90 band; the A/B control was 70.
            assert str(fields["expert_hit_target"]) == canon["--expert-hit-target"], family
        if "--ram-experts-mib" in canon:
            # Qwen3.6 records the RAM-expert pool at -1 (auto-fit all).
            want = "-1" if family == "qwen36" else canon["--ram-experts-mib"]
            assert str(fields["ram_experts"]) == want, family
        if "--vram-reserve-mib" in canon:
            assert str(fields["vram_reserve"]) == canon["--vram-reserve-mib"], family


def test_a_new_launcher_applies_the_shipped_preset() -> None:
    # The template is resolved through the shipped presets file; passing the arch in the wrong
    # argument slot silently disabled it, and a created launcher then carried the bare defaults.
    mapping = args.new_model_flags("qwen35moe")
    assert mapping["--temperature"] == "0.6"
    assert mapping["--top-p"] == "0.95"
    assert mapping["--top-k"] == "20"


def test_the_shipped_catalog_rows_carry_the_canon() -> None:
    rows = json.loads((LAUNCHER_DIR / "models.json").read_text(encoding="utf-8"))["models"]
    for row in rows:
        arch = str(row.get("arch"))
        if arch not in CANON:
            continue
        canon = CANON[arch]
        for field, flag in (
            ("ctx", "--max-context"),
            ("kv", "--kv"),
            ("batch", "--prompt-batch"),
            ("window", "--window"),
        ):
            assert str(row[field]) == canon[flag], (row["id"], field)
        # No swaps pin: blank is the engine default (every resident slot in
        # flight, the derived streaming bound); a pinned number caps it.
        assert str(row["swaps"]) == "", row["id"]
        assert str(row["tail_skip"]) == canon["--tail-skip"], row["id"]
        assert str(row["threads"]) == ("6" if arch == "qwen35moe" else "auto"), row["id"]
        assert str(row.get("kv_rotate", "on")) != "off", row["id"]
        if "--ram-experts-mib" in canon:
            want = "-1" if arch == "qwen35moe" else canon["--ram-experts-mib"]
            assert str(row["ram_experts"]) == want, row["id"]
        if "--vram-reserve-mib" in canon:
            assert str(row["vram_reserve"]) == canon["--vram-reserve-mib"], row["id"]


def test_the_two_drafters_are_mutually_exclusive_and_ngram_is_free() -> None:
    row = {"args": args.new_model_flags("qwen35moe", {})}
    args.set_model_arg_value(row, "--mtp", "on")
    assert args.get_model_arg_value(row, "--draft") == "off"
    assert args.get_model_arg_value(row, "--ngram") == "on"
    args.set_model_arg_value(row, "--draft", "on")
    assert args.get_model_arg_value(row, "--mtp") == "off"
    assert args.get_model_arg_value(row, "--ngram") == "on"
    args.set_model_arg_value(row, "--ngram", "off")
    assert args.get_model_arg_value(row, "--mtp") == "off"
    assert args.get_model_arg_value(row, "--draft") == "on"


def test_the_policy_diagnostics_are_in_the_lab_registry() -> None:
    from hyperlab.services import flag_docs, flags

    for name in ("HYPER_POLICY_STATS", "HYPER_CARD_ROUTING"):
        row = flags.flag(name)
        assert row is not None, name
        assert row.group == "ENVIRONMENT", name
        assert row.env is True and row.kind == "switch", name
        assert flag_docs.is_documented(name, ""), name


def test_the_editor_draws_three_drafter_groups() -> None:
    from hyperlab.pages.editor import layout

    assert layout.GROUP_ITEMS["DRAFT"] == ("draft", "window", "draft_model")
    assert layout.GROUP_ITEMS["MTP"] == ("mtp", "mtp_guesses", "draft_vocab")
    assert layout.GROUP_ITEMS["NGRAM"] == ("ngram", "ngram_guesses", "ngram_match")
    assert layout.LIST_GROUP_ORDER.index("DRAFT") < layout.LIST_GROUP_ORDER.index("MTP")
    assert layout.LIST_GROUP_ORDER.index("MTP") < layout.LIST_GROUP_ORDER.index("NGRAM")


def test_the_lab_writes_no_legacy_drafter_names() -> None:
    from hyperlab.services import flags

    names = {row.name for row in flags.all_rows()}
    assert "--lookup" not in names
    assert "--no-draft" not in names
    assert {"--draft", "--mtp", "--ngram"} <= names


def test_the_shipped_qwen4_256k_concurrency_presets() -> None:
    """Four Qwen4 arms, one per runner count: 262144 context and that many runners.

    Owner order 2026-12-10: a preset sets the context per runner, so every one of
    the four rows carries the full 262144 and only ``sequences`` moves.  They are
    clones of the Qwen4 131k row: every other field matches, which is how an
    engine tuning change reaches all four arms at once.  Qwen4 names the runner
    count with ``--parallel`` (never the legacy ``--batch``), so the row's
    ``sequences`` ladder is asserted on the argv too.
    """
    entries, _note = presets.read_presets(LAUNCHER_DIR / "presets.json")
    by_name = {
        str(entry.get("name")): entry
        for entry in entries
        if str(entry.get("family")) == "qwen4"
    }
    baseline = by_name["Qwen4 131k"]["fields"]
    for count in (1, 2, 3, 4):
        name = f"Qwen4 256k conc{count}"
        assert name in by_name, name
        fields = by_name[name]["fields"]
        assert fields["ctx"] == 262144, name
        assert fields["sequences"] == count, name
        assert fields["expert_hit_target"] == 85, name
        for key, value in baseline.items():
            if key in ("ctx", "sequences"):
                continue
            assert fields[key] == value, (name, key, fields.get(key), value)

        row = {
            "id": "row-qwen4exp",
            "name": "Qwen4",
            "family": "qwen4",
            "arch": "qwen4exp",
            "gguf": "qwen4exp.gguf",
        }
        args.initialize(row)
        presets.apply_preset(row, by_name[name])
        argv = args.model_engine_args(row)
        assert "--batch" not in argv, (name, argv)
        assert argv[argv.index("--max-context") + 1] == "262144", (name, argv)
        assert argv[argv.index("--parallel") + 1] == str(count), (name, argv)


