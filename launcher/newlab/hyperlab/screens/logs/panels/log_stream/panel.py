"""Compatibility alias: the logs UI lives in ``hyperlab.pages.logs``."""

import sys

from hyperlab.pages.logs.panels.log_stream import panel as _impl

sys.modules[__name__] = _impl
