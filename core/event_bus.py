from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable
from uuid import uuid4

from core.audit_log import AuditLog


EventHandler = Callable[["Event"], None]


@dataclass
class Event:
    event_id: str
    event_type: str
    source: str
    payload: dict[str, Any]
    created_at: str


class EventBus:
    def __init__(self, audit_log: AuditLog | None = None) -> None:
        self.audit = audit_log or AuditLog()
        self.subscribers: dict[str, list[EventHandler]] = defaultdict(list)

    def subscribe(
        self,
        event_type: str,
        handler: EventHandler,
    ) -> None:
        if handler not in self.subscribers[event_type]:
            self.subscribers[event_type].append(handler)

        self.audit.record(
            action="subscribe_event",
            status="completed",
            module="event_bus",
            details={
                "event_type": event_type,
                "handler": getattr(handler, "__name__", repr(handler)),
            },
        )

    def unsubscribe(
        self,
        event_type: str,
        handler: EventHandler,
    ) -> None:
        handlers = self.subscribers.get(event_type, [])

        if handler in handlers:
            handlers.remove(handler)

        self.audit.record(
            action="unsubscribe_event",
            status="completed",
            module="event_bus",
            details={
                "event_type": event_type,
                "handler": getattr(handler, "__name__", repr(handler)),
            },
        )

    def publish(
        self,
        event_type: str,
        source: str,
        payload: dict[str, Any] | None = None,
    ) -> Event:
        event = Event(
            event_id=str(uuid4()),
            event_type=event_type,
            source=source,
            payload=payload or {},
            created_at=datetime.now().isoformat(timespec="seconds"),
        )

        self.audit.record(
            action="publish_event",
            status="created",
            module="event_bus",
            details=asdict(event),
        )

        handlers = list(self.subscribers.get(event_type, []))

        for handler in handlers:
            try:
                handler(event)

                self.audit.record(
                    action="handle_event",
                    status="completed",
                    module="event_bus",
                    details={
                        "event_id": event.event_id,
                        "event_type": event.event_type,
                        "handler": getattr(
                            handler,
                            "__name__",
                            repr(handler),
                        ),
                    },
                )

            except Exception as error:
                self.audit.record(
                    action="handle_event",
                    status="failed",
                    module="event_bus",
                    risk="medium",
                    details={
                        "event_id": event.event_id,
                        "event_type": event.event_type,
                        "handler": getattr(
                            handler,
                            "__name__",
                            repr(handler),
                        ),
                        "error": str(error),
                    },
                )

                raise

        return event