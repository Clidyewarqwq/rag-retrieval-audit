"""Synchronous in-process event bus.

Handlers run in subscription order; a failing handler is collected into the
returned error list instead of aborting the remaining handlers, so audit
hooks (logging, metrics) can never break retrieval.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

Handler = Callable[["Event"], None]


@dataclass(frozen=True)
class Event:
    name: str
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class EventBus:
    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = {}
        self.history: list[Event] = []

    def subscribe(self, name: str, handler: Handler) -> Handler:
        self._handlers.setdefault(name, []).append(handler)
        return handler

    def on(self, name: str) -> Callable[[Handler], Handler]:
        def deco(fn: Handler) -> Handler:
            return self.subscribe(name, fn)
        return deco

    def publish(self, name: str, **payload: Any) -> list[Exception]:
        event = Event(name=name, payload=dict(payload))
        self.history.append(event)
        errors: list[Exception] = []
        for handler in self._handlers.get(name, []) + self._handlers.get("*", []):
            try:
                handler(event)
            except Exception as exc:  # hooks must not break the pipeline
                errors.append(exc)
        return errors

    def names(self) -> list[str]:
        return sorted(self._handlers)
