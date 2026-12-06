"""Shim: see ``hyperlab.pages.logs``."""

from hyperlab.screens.logs.panels.log_list import panel as _panel

globals().update({k: v for k, v in vars(_panel).items() if not k.startswith("__")})
