"""Compatibility alias: the logs UI lives in ``hyperlab.pages.logs``."""

import sys

from hyperlab.pages.logs import search as _impl

sys.modules[__name__] = _impl
