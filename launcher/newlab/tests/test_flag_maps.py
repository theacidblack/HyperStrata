"""The flag maps must agree: registry, args pairs, template fields and the seeds.

A registry row with a ``field`` is stored in that row field and read back from a
launcher's ``args`` map.  Four maps carry that wiring: the flag registry, the
``ARG_FIELD_PAIRS`` map, the ``_TEMPLATE_FIELDS`` map, and the hand-kept ``values``
dictionary inside ``new_model_flags``.  When one map loses an entry the flag is
silently dropped from a launcher that ``new_model_flags`` builds.  That is the
E2/F3 defect in ``RAW/audit/qwen4-latency-2026-12-06/05-serve.md``: ``--idx-kv``
was wired into the first three maps but absent from the seeds, so a fresh Qwen4
launcher never wrote ``--idx-kv`` unless a preset supplied ``idx_kv``.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import args, flags  # noqa: E402

# A flag whose row field is written by a special branch instead of a pair row.
NO_ARG_FIELD_PAIR: frozenset[str] = frozenset(
    {
        # The three drafter switches keep a boolean twin: set_model_arg_value and
        # sync_args_to_fields write `draft`, `mtp` and `ngram` directly.
        "--draft",
        "--mtp",
        "--ngram",
        # --phase-swap is one flag built from two fields (phase_prefill and
        # phase_decode); sync_fields_to_args writes the pair itself.
        flags.PHASE_SWAP,
    }
)

# A flag with no reverse template entry.
NO_TEMPLATE_FIELD: frozenset[str] = frozenset(
    {
        # The preset carries `phase_prefill` and `phase_decode`, never a
        # `--phase-swap` key, so there is nothing to reverse-map here.
        flags.PHASE_SWAP,
    }
)


def _seed_flag_names() -> set[str]:
    """The flag names the hand-kept ``values`` literal in ``new_model_flags`` seeds.

    The dictionary is local to the function, so read it from the source.  A
    regex would match the other maps too; the AST finds the one dict literal
    assigned to ``values``.
    """
    tree = ast.parse(Path(args.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if "values" not in names or not isinstance(value, ast.Dict):
            continue
        keys: set[str] = set()
        for key in value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
            elif isinstance(key, ast.Attribute):
                # One key is the module constant ``flags.PHASE_SWAP``, not a
                # string literal; read it from the live module.
                keys.add(str(getattr(flags, key.attr)))
        return keys
    raise AssertionError("new_model_flags no longer has a `values` dict literal to check")


def test_every_fielded_flag_is_in_every_map() -> None:
    seeds = _seed_flag_names()
    for row in flags.flag_registry():
        if not row.field:
            # No field: the value lives in free text, the environment or a
            # switch twin, so none of these four maps owns a row for it.
            continue
        if row.name not in NO_ARG_FIELD_PAIR:
            assert row.name in args.ARG_FIELD_PAIRS, row.name
            assert args.ARG_FIELD_PAIRS[row.name] == row.field, row.name
        if row.name not in NO_TEMPLATE_FIELD:
            assert row.field in args._TEMPLATE_FIELDS, row.field
            assert args._TEMPLATE_FIELDS[row.field] == row.name, row.field
        assert row.name in seeds, row.name


def test_a_fresh_qwen4_launcher_carries_idx_kv() -> None:
    # f16 is the default: an agent session looped on the q4_0 indexer and stopped on f16.
    mapping = args.new_model_flags("qwen4exp", template={})
    assert mapping.get("--idx-kv") == "f16"

    argv = args.model_engine_args({"arch": "qwen4exp", "args": mapping})
    assert "--idx-kv" in argv
    assert argv[argv.index("--idx-kv") + 1] == "f16"


def test_a_launcher_that_sets_idx_kv_writes_it() -> None:
    # A preset value reaches the map through _TEMPLATE_FIELDS.
    preset = args.new_model_flags("qwen4exp", template={"fields": {"idx_kv": "q8_0"}})
    assert preset["--idx-kv"] == "q8_0"

    # The editor writes it back through ARG_FIELD_PAIRS, value and display twin.
    row = {"arch": "qwen4exp", "args": args.new_model_flags("qwen4exp", template={})}
    args.set_model_arg_value(row, "--idx-kv", "fp16")
    assert args.get_model_arg_value(row, "--idx-kv") == "fp16"
    assert row["idx_kv"] == "fp16"
