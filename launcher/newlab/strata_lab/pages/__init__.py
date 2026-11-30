"""One module per lab page."""

from .engine import EnginePage
from .heat import HeatPage
from .logs import LogsPage
from .models import ModelsPage
from .server import ServerPage
from .settings import SettingsPage

__all__ = [
    "EnginePage",
    "ModelsPage",
    "ServerPage",
    "HeatPage",
    "LogsPage",
    "SettingsPage",
]
