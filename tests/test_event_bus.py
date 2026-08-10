"""Unit tests for core.event_bus.EventBus."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.event_bus import Event, EventBus


def test_publish_creates_event_with_expected_fields(tmp_path: Path) -> None:
    bus = EventBus()

    event = bus.publish(
        event_type="external_drive_connected",
        source="windows_monitor",
        payload={"drive": "D:", "free_space_tb": 1.38},
    )

    assert isinstance(event, Event)
    assert event.event_type == "external_drive_connected"
    assert event.source == "windows_monitor"
    assert event.payload == {"drive": "D:", "free_space_tb": 1.38}
    assert event.event_id
    assert event.created_at


def test_publish_with_no_payload_defaults_to_empty_dict() -> None:
    bus = EventBus()

    event = bus.publish(event_type="ping", source="test")

    assert event.payload == {}


def test_subscribed_handler_receives_published_event() -> None:
    bus = EventBus()
    received: list[Event] = []

    def handler(event: Event) -> None:
        received.append(event)

    bus.subscribe(event_type="drive_connected", handler=handler)
    bus.publish(event_type="drive_connected", source="test", payload={"drive": "D:"})

    assert len(received) == 1
    assert received[0].payload["drive"] == "D:"


def test_handler_not_called_for_different_event_type() -> None:
    bus = EventBus()
    received: list[Event] = []

    bus.subscribe(event_type="type_a", handler=received.append)
    bus.publish(event_type="type_b", source="test")

    assert received == []


def test_subscribing_same_handler_twice_only_registers_once() -> None:
    bus = EventBus()
    call_count = 0

    def handler(event: Event) -> None:
        nonlocal call_count
        call_count += 1

    bus.subscribe(event_type="type_a", handler=handler)
    bus.subscribe(event_type="type_a", handler=handler)
    bus.publish(event_type="type_a", source="test")

    assert call_count == 1


def test_unsubscribe_stops_handler_from_receiving_events() -> None:
    bus = EventBus()
    received: list[Event] = []

    bus.subscribe(event_type="type_a", handler=received.append)
    bus.unsubscribe(event_type="type_a", handler=received.append)
    bus.publish(event_type="type_a", source="test")

    assert received == []


def test_publish_reraises_handler_exception() -> None:
    bus = EventBus()

    def failing_handler(event: Event) -> None:
        raise RuntimeError("handler exploded")

    bus.subscribe(event_type="type_a", handler=failing_handler)

    with pytest.raises(RuntimeError, match="handler exploded"):
        bus.publish(event_type="type_a", source="test")


def test_multiple_handlers_all_receive_event() -> None:
    bus = EventBus()
    first: list[Event] = []
    second: list[Event] = []

    bus.subscribe(event_type="type_a", handler=first.append)
    bus.subscribe(event_type="type_a", handler=second.append)
    bus.publish(event_type="type_a", source="test")

    assert len(first) == 1
    assert len(second) == 1
