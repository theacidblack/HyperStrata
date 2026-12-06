"""Compatibility shims: the logs page and its parts live in ``hyperlab.screens.logs``.

The Server page hosts the same log surface, so the implementation moved to a
shared home and no page imports another page.  These modules keep the old
import paths working for the page registry and the tests.
"""

from hyperlab.screens.logs import LogsPage, colour_line  # noqa: F401

__all__ = ["LogsPage", "colour_line"]
