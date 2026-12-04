"""tests/arch/registry_parity_test.py - one family table per layer, and they must say the same thing.

Four layers: the engine (src/hyper/engine.cpp), the server (serve/archs.py), the legacy lab
(launcher/legacy/lab/archs.ps1) and the new lab (launcher/newlab/hyperlab/services/{models,archs}.py).
Each layer owns a row.  This test reads all four and compares them, because a family added to one
layer and half-added to another is how a model loads and then answers with the wrong template, or
is offered in the lab and refused by the engine.

`inkling2_loop` is the one documented divergence: the engine loads it through the Inkling 2 unit, the
server resolves it, and the lab refuses it by owner decision.  It is asserted as a refusal, not
compared as an accepted lab arch.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
FAMILIES = {"qwen36", "flint", "inkling2", "qwen4"}
LAB_REFUSED_BY_DESIGN = {"inkling2_loop"}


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
    canonical = [k for k in engine_archs() if k not in ("clover_moe", "inkling2_loop")]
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


def _newlab_row(path: Path, head: str) -> dict:
    """The qwen4 row of a newlab table, read as text (the package's __init__ imports the TUI)."""
    text = path.read_text(encoding="utf-8")
    m = re.search(head + r'(.*?)\n    \),', text, re.S)
    if not m:
        return {}
    b = m.group(0)

    def names(field: str) -> list[str]:
        mm = re.search(field + r"=\(([^)]*)\)", b)
        return re.findall(r'"([a-z0-9_]+)"', mm.group(1)) if mm else []

    def flag(field: str) -> bool:
        mm = re.search(field + r"=(True|False)", b)
        return bool(mm and mm.group(1) == "True")

    refused = re.search(r"refused[=:]\s*[\{\(]([^}\)]*)", b)
    return {
        "archs": names("archs"),
        "scan": names("scan_archs") if "scan_archs=" in b else names("scan_names"),
        "kv": names("kv_formats"),
        "vision": flag("vision"),
        "draft": names("draft"),
        "refused": re.findall(r'"([a-z0-9_]+)"', refused.group(1)) if refused else [],
    }


def newlab() -> tuple[dict, dict]:
    base = DEV / "launcher/newlab/hyperlab/services"
    return (_newlab_row(base / "models.py", r'Family\(\s*key="qwen4"'),
            _newlab_row(base / "archs.py", r'ArchRow\(\s*family="qwen4"'))


def main() -> int:
    s = Suite("registry_parity")
    eng_archs = engine_archs()
    eng_kv = engine_kv()
    lab = lab_rows()
    fam, aliases, vision = serve()
    models_row, archs_row = newlab()

    # One set of GGUF arch strings across the layers.  `tiel36` is a preset alias, not a GGUF
    # architecture, so the server may carry it and the engine need not.
    serve_archs = {a for a in aliases if a != "tiel36"}
    lab_archs = {a for row in lab.values() for a in row["archs"]}
    s.eq(set(eng_archs), serve_archs, "the engine and the server accept the same GGUF archs")
    s.eq(set(eng_archs) - LAB_REFUSED_BY_DESIGN, lab_archs,
         "the engine and the lab accept the same GGUF archs but inkling2_loop, which the lab refuses")
    s.eq(set(eng_archs), {"qwen35moe", "clover_moe", "flint", "inkling2", "inkling2_loop", "qwen4exp"},
         "the six arch strings are exact")

    # One set of family names.
    s.eq(fam, FAMILIES, "the server families are the four")
    s.eq(set(lab), FAMILIES, "the lab families are the four")
    s.eq(set(eng_archs.values()), FAMILIES, "the engine maps every arch to one of the four")

    # The mapping agrees arch by arch, through every layer.
    for arch in eng_archs:
        if arch in LAB_REFUSED_BY_DESIGN:
            continue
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

    # Pictures: Flint and Qwen4 have none, Qwen3.6 and Inkling 2 do, and clover_moe is the one arch
    # inside a picture family that opts out.
    s.eq(vision.get("flint"), False, "the server says Flint reads text only")
    s.eq(vision.get("qwen4"), False, "the server says Qwen4 reads text only")
    s.eq(vision.get("qwen36"), True, "the server gives Qwen3.6 a projector")
    s.eq(vision.get("inkling2"), True, "the server gives Inkling 2 a projector")
    s.eq(lab["flint"]["vision"], False, "the lab says Flint reads text only")
    s.eq(lab["qwen4"]["vision"], False, "the lab says Qwen4 reads text only")
    s.eq(lab["qwen36"]["vision"], True, "the lab gives Qwen3.6 pictures")
    s.eq(lab["inkling2"]["vision"], True, "the lab gives Inkling 2 pictures")
    s.eq(lab["qwen36"]["no_vision"], ["clover_moe"], "the lab knows clover_moe reads no pictures")

    # The fourth table (the new lab) and the Qwen4 row itself: the four layers agree, and the arch is
    # registered and scannable now that the trunk answers (the MTP drafter stays off until phase 8).
    s.eq(eng_archs.get("qwen4exp"), "qwen4", "the engine maps qwen4exp to the qwen4 family")
    s.eq(aliases.get("qwen4exp"), "qwen4", "the server maps qwen4exp to the qwen4 family")
    s.eq([name for name, row in lab.items() if "qwen4exp" in row["archs"]], ["qwen4"],
         "the legacy lab owns qwen4exp under qwen4")
    s.eq(models_row.get("archs"), ["qwen4exp"], "the new lab models.py registers qwen4exp")
    s.eq(archs_row.get("archs"), ["qwen4exp"], "the new lab archs.py registers qwen4exp")
    s.eq(models_row.get("scan"), ["qwen4exp"], "the new lab scans qwen4exp")
    s.eq(archs_row.get("scan"), ["qwen4exp"], "the new lab archs.py scans qwen4exp")
    s.eq(models_row.get("refused"), [], "the new lab models.py launches qwen4exp")
    s.eq(archs_row.get("refused"), [], "the new lab archs.py launches qwen4exp")
    s.eq(models_row.get("vision"), False, "the new lab says Qwen4 reads text only")
    s.eq(archs_row.get("vision"), False, "the new lab archs.py says Qwen4 reads text only")
    s.eq(sorted(models_row.get("kv", [])), ["fp16", "q4_0", "q8_0"], "the new lab gives Qwen4 the three KV formats")
    s.eq(archs_row.get("draft"), ["mtp"], "the new lab archs.py gives Qwen4 an MTP draft")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
