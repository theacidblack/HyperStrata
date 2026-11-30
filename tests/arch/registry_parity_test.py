"""tests/arch/registry_parity_test.py - one family table per layer, and they must say the same thing.

Three arches, three layers: the engine (src/hyper/engine.cpp), the server (serve/archs.py) and the
lab (launcher/legacy/lab/archs.ps1).  Each layer owns a row.  This test reads all three and compares them,
because a family added to one layer and half-added to another is how a model loads and then answers
with the wrong template, or is offered in the lab and refused by the engine.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
FAMILIES = {"qwen36", "flint", "inkling2"}


def engine_archs() -> dict[str, str]:
    text = (DEV / "src/hyper/engine.cpp").read_text(encoding="utf-8")
    pat = re.compile(r'\{"([a-z0-9_]+)",\s*Family::k(\w+),')
    return {m.group(1): m.group(2).lower() for m in pat.finditer(text)}


def engine_kv() -> dict[str, tuple[bool, bool, bool]]:
    text = (DEV / "src/hyper/engine.cpp").read_text(encoding="utf-8")
    # /* kQwen36   */ {"qwen35moe", "qwen35moe", true, true, true, true, ...
    pat = re.compile(
        r'\{\s*"[a-z0-9_]+",\s*"[^"]+",\s*(true|false),\s*(true|false),\s*(true|false),\s*(true|false),'
    )
    rows = [(m.group(1) == "true", m.group(2) == "true", m.group(3) == "true") for m in pat.finditer(text)]
    canonical = [k for k in engine_archs() if k != "clover_moe"]
    return dict(zip(canonical, rows))


def lab_rows() -> dict[str, dict]:
    text = (DEV / "launcher/legacy/lab/archs.ps1").read_text(encoding="utf-8")
    pat = re.compile(
        r'Family = "(\w+)".*?Archs = @\(([^)]*)\).*?KvFormats = @\(([^)]*)\).*?Vision = \$(true|false)'
        r'(?:.*?NoVision = @\(([^)]*)\))?',
        re.S,
    )
    out = {}
    for m in pat.finditer(text):
        out[m.group(1)] = {
            "archs": re.findall(r'"([a-z0-9_]+)"', m.group(2)),
            "kv": re.findall(r'"([a-z0-9_]+)"', m.group(3)),
            "vision": m.group(4) == "true",
            "no_vision": re.findall(r'"([a-z0-9_]+)"', m.group(5) or ""),
        }
    return out


def serve() -> tuple[set[str], dict[str, str], dict]:
    text = (DEV / "serve/archs.py").read_text(encoding="utf-8")
    fam = re.search(r"FAMILIES = \(([^)]*)\)", text).group(1)
    families = set(re.findall(r'"(\w+)"', fam))
    alias_block = text.split("ALIASES = {", 1)[1].split("}", 1)[0]
    aliases = dict(re.findall(r'"([a-z0-9_]+)":\s*"(\w+)"', alias_block))
    vision = {}
    block = text.split("VISION = {", 1)[1].split("\n}", 1)[0]
    for m in re.finditer(r'"(\w+)":\s*\{"projector":\s*(None|"[^"]+")', block):
        vision[m.group(1)] = m.group(2) != "None"
    return families, aliases, vision


def main() -> int:
    s = Suite("registry_parity")
    eng_archs = engine_archs()
    eng_kv = engine_kv()
    lab = lab_rows()
    fam, aliases, vision = serve()

    # One set of GGUF arch strings across the three layers.  `tiel36` is a preset alias, not a GGUF
    # architecture, so the server may carry it and the engine need not.
    serve_archs = {a for a in aliases if a != "tiel36"}
    lab_archs = {a for row in lab.values() for a in row["archs"]}
    s.eq(set(eng_archs), serve_archs, "the engine and the server accept the same GGUF archs")
    s.eq(set(eng_archs), lab_archs, "the engine and the lab accept the same GGUF archs")
    s.eq(set(eng_archs), {"qwen35moe", "clover_moe", "flint", "inkling2"}, "the four arch strings are exact")

    # One set of family names.
    s.eq(fam, FAMILIES, "the server families are the three")
    s.eq(set(lab), FAMILIES, "the lab families are the three")
    s.eq(set(eng_archs.values()), FAMILIES, "the engine maps every arch to one of the three")

    # The mapping agrees arch by arch, through every layer.
    for arch in eng_archs:
        family = eng_archs[arch]
        s.eq(aliases.get(arch), family, f"{arch} maps to {family} in the server")
        owner = [name for name, row in lab.items() if arch in row["archs"]]
        s.eq(owner, [family], f"{arch} is owned by {family} in the lab")

    # KV: every family takes all three formats, q4_0 first in the lab.
    for family, row in lab.items():
        s.eq(row["kv"][0], "q4_0", f"{family} lists q4_0 first")
        s.eq(sorted(row["kv"]), ["fp16", "q4_0", "q8_0"], f"{family} offers the three formats")
    for arch, flags in eng_kv.items():
        s.eq(flags, (True, True, True), f"the engine gives {arch} q4_0, q8_0 and fp16")

    # Pictures: Flint has none, the other two do, and clover_moe is the one arch that opts out.
    s.eq(vision.get("flint"), False, "the server says Flint reads text only")
    s.eq(vision.get("qwen36"), True, "the server gives Qwen3.6 a projector")
    s.eq(vision.get("inkling2"), True, "the server gives Inkling 2 a projector")
    s.eq(lab["flint"]["vision"], False, "the lab says Flint reads text only")
    s.eq(lab["qwen36"]["vision"], True, "the lab gives Qwen3.6 pictures")
    s.eq(lab["inkling2"]["vision"], True, "the lab gives Inkling 2 pictures")
    s.eq(lab["qwen36"]["no_vision"], ["clover_moe"], "the lab knows clover_moe reads no pictures")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
