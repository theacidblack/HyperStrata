"""Product names come from brand.py only."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import brand  # noqa: E402

LAB = NEWLAB_DIR / "hyperlab"
FORBIDDEN = ("HYPERSTRATA", "HyperStrata")


def test_brand_module_is_the_one_source() -> None:
    assert brand.PRODUCT == "HYPERSTRATA"
    assert brand.FAMILY == "HyperStrata"
    assert brand.TITLE.endswith("Lab")


def test_no_product_name_literal_outside_brand() -> None:
    offenders = []
    for path in LAB.rglob("*.py"):
        if path.name == "brand.py":
            continue
        text = path.read_text(encoding="utf-8")
        for word in FORBIDDEN:
            if word in text:
                offenders.append(f"{path.relative_to(LAB)}: {word}")
    assert offenders == []


def test_shell_reads_the_brand_module() -> None:
    source = (LAB / "app.py").read_text(encoding="utf-8")
    chrome = (LAB / "shell" / "chrome.py").read_text(encoding="utf-8")
    assert "brand.PRODUCT" in chrome
    assert "brand.FAMILY" in source
