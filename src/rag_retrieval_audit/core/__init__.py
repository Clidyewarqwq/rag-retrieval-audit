"""Core building blocks shared by every sub-package (events, plugins).

Layout mirrors a Go monorepo: leaf packages depend on ``core``, never the
other way round, and cross-package communication goes through events or the
plugin registry instead of direct imports.
"""
from .events import Event, EventBus
from .plugins import PluginRegistry, RegistryError

__all__ = ["Event", "EventBus", "PluginRegistry", "RegistryError"]
