"""Named plugin registry with duplicate protection and entry-point loading."""
from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class RegistryError(ValueError):
    pass


class PluginRegistry(Generic[T]):
    """Register factories/objects under a name; lookup never silently swaps."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T, *, replace: bool = False) -> T:
        if not name or not name.strip():
            raise RegistryError(f"{self.kind} plugin name must not be empty")
        if name in self._items and not replace:
            raise RegistryError(f"{self.kind} plugin {name!r} already registered")
        self._items[name] = item
        return item

    def decorator(self, name: str) -> Callable[[T], T]:
        def deco(item: T) -> T:
            return self.register(name, item)
        return deco

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise RegistryError(
                f"unknown {self.kind} plugin {name!r}; "
                f"available: {', '.join(self.names()) or '(none)'}") from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def load_entry_points(self, group: str) -> list[str]:
        """Load third-party plugins advertised via packaging entry points."""
        loaded: list[str] = []
        try:
            eps = entry_points(group=group)
        except TypeError:  # very old importlib.metadata
            eps = entry_points().get(group, [])  # type: ignore[attr-defined]
        for ep in eps:
            if ep.name not in self._items:
                self.register(ep.name, ep.load())
                loaded.append(ep.name)
        return loaded
