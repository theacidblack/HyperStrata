"""Structure rules from ARCHITECTURE.md."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import PAGE_NAMES  # noqa: E402

LAB = NEWLAB_DIR / "hyperlab"
PAGES = LAB / "pages"
COMPONENTS = LAB / "components"

PAGE_KEYS = (
    "engine",
    "models",
    "launchers",
    "server",
    "architecture",
    "logs",
    "settings",
)
COMPONENT_NAMES = (
    "nav_item",
    "notices",
    "panel_grid",
    "status_chip",
    "stat",
    "card",
    "panel",
    "section",
    "kv_row",
    "section_label",
    "action_chip",
    "meter",
    "list_row",
    "form_row",
    "empty_state",
    "dialog",
    "log_line",
    "toolbar",
    "toast",
)


def test_page_names_match_folders() -> None:
    assert len(PAGE_NAMES) == len(PAGE_KEYS)
    for key in PAGE_KEYS:
        assert (PAGES / key / "page.py").is_file(), key


def test_every_page_has_at_least_one_panel() -> None:
    for key in PAGE_KEYS:
        panels = PAGES / key / "panels"
        assert panels.is_dir(), key
        found = list(panels.glob("*/panel.py"))
        assert found, f"{key} has no panels"


def test_every_component_is_a_folder_with_css() -> None:
    folders = sorted(
        item.name for item in COMPONENTS.iterdir() if item.is_dir() and item.name != "__pycache__"
    )
    assert folders == sorted(COMPONENT_NAMES)
    for name in COMPONENT_NAMES:
        assert (COMPONENTS / name / "widget.py").is_file(), name
        assert (COMPONENTS / name / "__init__.py").is_file(), name
        source = (COMPONENTS / name / "widget.py").read_text(encoding="utf-8")
        assert "DEFAULT_CSS" in source, name


def test_app_mounts_pages_only() -> None:
    source = (LAB / "app.py").read_text(encoding="utf-8")
    assert "panels" not in source
    for name in COMPONENT_NAMES:
        build = f"from .components.{name}"
        assert build not in source
    # The page registry moved to the shell's navigation owner, and it is the
    # one place that imports pages.
    navigation = (LAB / "shell" / "navigation.py").read_text(encoding="utf-8")
    assert "from ..pages" in navigation or "PAGE_CLASSES" in navigation
    for key in PAGE_KEYS:
        assert (PAGES / key / "page.py").is_file(), key


# design.md 8.10: Logs is a hidden tab, and the Server page hosts the Logs view
# so the run log stays one key away inside the Server tab.  That one direction
# is the only page-to-page import the design allows.
HOSTS = {("server", "logs")}


def test_no_page_imports_another_page() -> None:
    for key in PAGE_KEYS:
        for path in (PAGES / key).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for other in PAGE_KEYS:
                if other == key or (key, other) in HOSTS:
                    continue
                forbidden = (
                    f"from hyperlab.pages.{other}",
                    f"from ..{other}",
                    f"from ...{other}",
                    f"import hyperlab.pages.{other}",
                )
                for needle in forbidden:
                    assert needle not in text, f"{path} imports page {other}"


def test_tokens_folder_holds_the_token_modules() -> None:
    expected = {
        "__init__.py",
        "palette.py",
        "spacing.py",
        "type.py",
        "shape.py",
        "motion.py",
        "breakpoints.py",
        "theme.py",
    }
    found = {item.name for item in (LAB / "tokens").iterdir() if item.is_file()}
    assert expected <= found
