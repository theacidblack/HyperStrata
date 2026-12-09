"""Draft, projector and family candidates for the models and editor pages.

Split out of :mod:`hyperlab.services.models`; the public names are re-exported
there.  All discovery lives in :mod:`hyperlab.services.discovery`; this module
only binds it to the catalog and the row edits the pages ask for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import discovery
from .editor_fields import _int_value, family_of_row, set_field
from .model_families import NO_VISION_ARCHS
from .model_rows import catalog_paths

#: One file candidate.  Discovery owns the type; this name is re-exported so
#: pages that import ``models.Candidate`` keep working.
Candidate = discovery.Candidate


def _catalog_paths(lab: Any) -> list[str]:
    """The GGUF files already in the catalog, for the draft scope."""
    return catalog_paths(lab)


def draft_candidates(lab: Any, row: dict[str, Any]) -> list[Candidate]:
    """Every draft file near this model, with its refusal reason."""
    return discovery.draft_candidates(row, _catalog_paths(lab))


def find_draft(lab: Any, row: dict[str, Any]) -> str:
    return discovery.find_draft(row, _catalog_paths(lab))


def draft_problem(row: dict[str, Any], draft: str) -> str:
    """Why one file cannot be this model's draft head, else ""."""
    return discovery.draft_problem(row, draft)


def projector_candidates(lab: Any, row: dict[str, Any]) -> list[Candidate]:
    return list(discovery.mmproj_candidates(row))


def find_projector(gguf: str) -> str:
    return discovery.find_mmproj(gguf)


def projector_candidates_for_path(gguf: str) -> list[Candidate]:
    return list(discovery.mmproj_candidates(gguf))


def use_draft(row: dict[str, Any], path: str) -> tuple[bool, str]:
    if not path:
        row["draft_model"] = ""
        return True, ""
    problem = draft_problem(row, path)
    if problem:
        return False, problem
    row["draft_model"] = path
    row["draft"] = True
    row["mtp"] = False
    if _int_value(row.get("window"), 1) < 2:
        row["window"] = 8
    return True, ""


def use_projector(row: dict[str, Any], path: str) -> tuple[bool, str]:
    family = family_of_row(row)
    arch = str(row.get("arch") or "")
    if family is None or not family.vision or arch in NO_VISION_ARCHS:
        return False, "this family runs text only"
    if not path:
        row["mmproj"] = ""
        row["vision"] = False
        return True, ""
    if not Path(path).is_file():
        return False, "the projector file is not there"
    row["mmproj"] = path
    row["vision"] = True
    return True, ""


def apply_family(row: dict[str, Any], family_key: str) -> tuple[bool, str]:
    return set_field(row, "family", family_key)


__all__ = [
    "Candidate",
    "apply_family",
    "draft_candidates",
    "draft_problem",
    "find_draft",
    "find_projector",
    "projector_candidates",
    "projector_candidates_for_path",
    "use_draft",
    "use_projector",
]
