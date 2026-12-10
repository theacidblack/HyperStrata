"""tests/core/qwen4_orphan_arms_test.py - the dead capture-miss / layer-graph arms stay gone.

graphs.cpp no longer reads HYPER_QWEN4_CAPTURE_MISS or HYPER_QWEN4_LAYER_GRAPH, yet
runtime/cli/defaults.hpp still defined kEnvCaptureMissDefault / kEnvLayerGraphDefault and
printed --defaults rows for them, and runtime/cli/main.cpp still printed --help lines.
Dead arms in help are a defect: help must match the readers.  The graph-split arm
(HYPER_QWEN4_GRAPH_SPLIT) is the successor and stays.

Source-shape test, no card and no model.  It fails if either orphan env name or constant
returns to the runtime/cli sources, if the graph-split arm loses its reader, --defaults row
or --help line, or if any of the key --defaults rows around the removed pair disappears.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
CLI = SRC / "runtime/cli"

ORPHAN_ENVS = ("HYPER_QWEN4_CAPTURE_MISS", "HYPER_QWEN4_LAYER_GRAPH")
ORPHAN_CONSTANTS = ("kEnvCaptureMissDefault", "kEnvLayerGraphDefault")
ORPHAN_ROWS = ('{"layer-graph"', '{"capture-miss"')

# Key --defaults rows that flank the removed pair; none of these may go with it.
KEY_ROWS = (
    "version", "lane", "max-context", "threads", "batch", "concurrency",
    "kv-slab-mib", "kv-host-mib", "window", "draft", "draft-max", "chunk-auto",
    "mtp-min-p", "splitk", "gear-period-s", "doorbell", "device-route",
    "mixed-route", "tier-plan", "netload-exec", "graph-split",
    "verify-device-hits", "cpu-down", "host-path", "attn-fast", "step-drain",
    "miss-promote", "expert-predict",
)


def main() -> int:
    s = Suite("qwen4_orphan_arms")
    cli_files = sorted(p for p in CLI.rglob("*") if p.suffix in (".hpp", ".cpp", ".h", ".cu"))
    s.check(bool(cli_files), "runtime/cli sources exist to scan")
    cli_text = "\n".join(p.read_text(encoding="utf-8") for p in cli_files)
    defaults = (CLI / "defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (CLI / "main.cpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    split = (SRC / "runtime/engine/graph_split.hpp").read_text(encoding="utf-8")

    # --- the orphans are gone from every runtime/cli source, and no reader returned in graphs.cpp.
    for env in ORPHAN_ENVS:
        s.lacks(cli_text, env, f"orphan env {env} absent from runtime/cli")
        s.lacks(graphs, env, f"graphs.cpp does not read {env}")
    for const in ORPHAN_CONSTANTS:
        s.lacks(cli_text, const, f"orphan constant {const} absent from runtime/cli")
    for row in ORPHAN_ROWS:
        s.lacks(defaults, row, f"orphan --defaults row {row} absent")
    s.lacks(defaults, "default_layer_graph", "orphan row reader default_layer_graph absent")
    s.lacks(defaults, "default_capture_miss", "orphan row reader default_capture_miss absent")
    s.lacks(main_cpp, "HYPER_QWEN4_LAYER_GRAPH", "--help drops the layer-graph line")
    s.lacks(main_cpp, "HYPER_QWEN4_CAPTURE_MISS", "--help drops the capture-miss line")

    # --- the successor arm is untouched: its reader, its --defaults row and its --help line.
    s.has(split, 'std::getenv("HYPER_QWEN4_GRAPH_SPLIT")', "graph-split still reads its own variable")
    s.has(defaults, '{"graph-split", default_graph_split,', "graph-split keeps its --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_GRAPH_SPLIT", "graph-split keeps its --help line")

    # --- no other --defaults row was removed with the pair: every key row is still present.
    present = [k for k in KEY_ROWS if f'{{"{k}",' in defaults]
    for key in KEY_ROWS:
        s.has(defaults, f'{{"{key}",', f"--defaults row {key} still present")
    s.eq(len(present), len(KEY_ROWS), "all key --defaults rows present")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
