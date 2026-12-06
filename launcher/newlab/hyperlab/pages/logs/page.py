"""Shim: see ``hyperlab.pages.logs``."""

from hyperlab.screens.logs import page as _page

globals().update({k: v for k, v in vars(_page).items() if not k.startswith("__")})
