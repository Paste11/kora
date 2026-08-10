from core.event_bus import Event, EventBus


received_events: list[Event] = []


def handle_drive_connected(event: Event) -> None:
    received_events.append(event)

    print("Handler received:")
    print(f"Type: {event.event_type}")
    print(f"Source: {event.source}")
    print(f"Drive: {event.payload.get('drive')}")


event_bus = EventBus()

event_bus.subscribe(
    event_type="external_drive_connected",
    handler=handle_drive_connected,
)

published_event = event_bus.publish(
    event_type="external_drive_connected",
    source="windows_monitor",
    payload={
        "drive": "D:",
        "free_space_tb": 1.38,
    },
)

print("\nPublished event:")
print(published_event)

print("\nEvents received:")
print(len(received_events))