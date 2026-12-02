"""One package per lab page. Panels live inside their page."""

from .architecture import ArchitecturePage
from .engine import EnginePage
from .launchers import LaunchersPage
from .logs import LogsPage
from .models import ModelsPage
from .onboarding import OnboardingScreen, PageScreen
from .server import ServerPage
from .settings import SettingsPage
from .setup import SetupPage
from .task import LoadScreen, TaskPage, UnloadScreen

__all__ = [
    "EnginePage",
    "ModelsPage",
    "ServerPage",
    "LaunchersPage",
    "LogsPage",
    "SettingsPage",
    "SetupPage",
    "TaskPage",
    "LoadScreen",
    "UnloadScreen",
    "OnboardingScreen",
    "PageScreen",
    "ArchitecturePage",
]
