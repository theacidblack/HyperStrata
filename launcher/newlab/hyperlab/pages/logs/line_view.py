"""Shim: see ``hyperlab.pages.logs``."""

from hyperlab.screens.logs import line_view as _mod

globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
