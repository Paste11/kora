"""Devices Ella has given Kora access to - starting with Govee lights.

Two transports, LAN first
-------------------------
**LAN** (preferred): Govee's local UDP protocol. No cloud, no API key,
no internet, and it keeps working when the router's WAN is down. The
device must have "LAN Control" enabled once in the Govee Home app.

**Cloud** (fallback): Govee's Developer API, used only when
``GOVEE_API_KEY`` is present in the environment. Kora never asks for that
key in chat and never stores it - Ella sets the environment variable
herself, exactly like ``ANTHROPIC_API_KEY``.

Permission model
----------------
The gate sits at *pairing*, not at every switch flip. Adding a device to
the allowlist is CONFIRM; controlling a device already on it is AUTO.
Consent attaches to the device once, because an assistant that asks
before every light toggle is an assistant nobody uses.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any

from kora_os.capabilities.registry import Capability
from kora_os.permissions.gate import Tier
from kora_os.settings import KORA_OS_DATA_DIRECTORY

#: Devices Ella has explicitly paired. Controlling anything not in here
#: is refused, so a stray device on the network cannot be driven.
PAIRED_DEVICES_FILE = KORA_OS_DATA_DIRECTORY / "devices.json"

# Govee LAN protocol constants.
_MULTICAST_GROUP = "239.255.255.250"
_SCAN_PORT = 4001       # where we send the scan request
_LISTEN_PORT = 4002     # where devices reply
_CONTROL_PORT = 4003    # where we send commands

_CLOUD_BASE = "https://developer-api.govee.com/v1"


def _load_paired() -> dict[str, Any]:
    if not PAIRED_DEVICES_FILE.exists():
        return {"devices": {}}

    try:
        return json.loads(PAIRED_DEVICES_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"devices": {}}


def _save_paired(data: dict[str, Any]) -> None:
    PAIRED_DEVICES_FILE.parent.mkdir(parents=True, exist_ok=True)
    PAIRED_DEVICES_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _lan_scan(timeout_seconds: float = 3.0) -> list[dict[str, Any]]:
    """Multicast a scan request and collect whatever answers."""

    request = json.dumps({
        "msg": {"cmd": "scan", "data": {"account_topic": "reserve"}}
    }).encode("utf-8")

    found: dict[str, dict[str, Any]] = {}

    listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        listener.bind(("0.0.0.0", _LISTEN_PORT))
        listener.settimeout(0.5)

        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)

        try:
            sender.sendto(request, (_MULTICAST_GROUP, _SCAN_PORT))
        finally:
            sender.close()

        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            try:
                payload, address = listener.recvfrom(4096)
            except socket.timeout:
                continue

            try:
                message = json.loads(payload.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

            data = message.get("msg", {}).get("data", {})
            device_id = data.get("device")

            if not device_id:
                continue

            found[device_id] = {
                "device_id": device_id,
                "model": data.get("sku") or data.get("model"),
                "ip": data.get("ip") or address[0],
                "transport": "lan",
            }
    finally:
        listener.close()

    return list(found.values())


def _cloud_devices() -> list[dict[str, Any]]:
    """List devices via the Govee cloud API, if a key is configured."""

    api_key = os.getenv("GOVEE_API_KEY", "").strip()

    if not api_key:
        return []

    import httpx

    response = httpx.get(
        f"{_CLOUD_BASE}/devices",
        headers={"Govee-API-Key": api_key},
        timeout=10.0,
    )
    response.raise_for_status()

    payload = response.json().get("data", {}).get("devices", [])

    return [
        {
            "device_id": item.get("device"),
            "model": item.get("model"),
            "name": item.get("deviceName"),
            "transport": "cloud",
            "supported_commands": item.get("supportCmds", []),
        }
        for item in payload
    ]


def discover_devices(timeout_seconds: float = 3.0) -> dict[str, Any]:
    """Find Govee devices on the local network (and in the cloud account)."""

    lan_error: str | None = None

    try:
        lan = _lan_scan(timeout_seconds)
    except OSError as error:
        lan, lan_error = [], str(error)

    cloud_error: str | None = None

    try:
        cloud = _cloud_devices()
    except Exception as error:
        cloud, cloud_error = [], f"{type(error).__name__}: {error}"

    paired = _load_paired().get("devices", {})

    discovered = lan + [
        item for item in cloud
        if item["device_id"] not in {entry["device_id"] for entry in lan}
    ]

    for item in discovered:
        item["paired"] = item["device_id"] in paired

    return {
        "discovered": discovered,
        "lan_count": len(lan),
        "cloud_count": len(cloud),
        "lan_error": lan_error,
        "cloud_error": cloud_error,
        "cloud_key_configured": bool(os.getenv("GOVEE_API_KEY", "").strip()),
        "note": (
            "LAN devices need 'LAN Control' switched on once in the Govee Home app. "
            "Cloud listing needs GOVEE_API_KEY set in the environment - Kora will "
            "never ask you for that key in chat."
        ),
    }


def pair_device(
    device_id: str,
    name: str,
    ip: str | None = None,
    model: str | None = None,
    transport: str = "lan",
) -> dict[str, Any]:
    """Add a device to the allowlist. CONFIRM tier - this is the consent point.

    After this, Kora can control the device without asking again. That is
    deliberate: the meaningful decision is "Kora may drive this light",
    not "Kora may drive this light *this once*".
    """

    data = _load_paired()

    data.setdefault("devices", {})[device_id] = {
        "device_id": device_id,
        "name": name,
        "ip": ip,
        "model": model,
        "transport": transport,
        "paired_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    _save_paired(data)

    return {
        "paired": name,
        "device_id": device_id,
        "note": "Kora can now control this device without asking each time.",
    }


def unpair_device(device_id: str) -> dict[str, Any]:
    """Revoke Kora's access to a device. CONFIRM tier."""

    data = _load_paired()
    removed = data.get("devices", {}).pop(device_id, None)

    if removed is None:
        raise ValueError(f"{device_id} is not paired.")

    _save_paired(data)
    return {"unpaired": removed.get("name", device_id)}


def list_paired_devices() -> dict[str, Any]:
    """Every device Kora is allowed to control."""

    devices = list(_load_paired().get("devices", {}).values())
    return {"devices": devices, "count": len(devices)}


def _resolve(device: str) -> dict[str, Any]:
    """Look a paired device up by id or by the name Ella gave it."""

    paired = _load_paired().get("devices", {})

    if device in paired:
        return paired[device]

    for entry in paired.values():
        if entry.get("name", "").lower() == device.lower():
            return entry

    raise PermissionError(
        f"'{device}' is not a paired device. Run discover_devices, then pair it "
        "first - Kora only controls devices you have explicitly added."
    )


def _lan_command(ip: str, command: str, data: dict[str, Any]) -> None:
    payload = json.dumps({"msg": {"cmd": command, "data": data}}).encode("utf-8")

    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        sender.sendto(payload, (ip, _CONTROL_PORT))
    finally:
        sender.close()


def _cloud_command(device_id: str, model: str, command: str, value: Any) -> dict[str, Any]:
    api_key = os.getenv("GOVEE_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "This device needs the cloud API, but GOVEE_API_KEY is not set in the "
            "environment."
        )

    import httpx

    response = httpx.put(
        f"{_CLOUD_BASE}/devices/control",
        headers={"Govee-API-Key": api_key, "Content-Type": "application/json"},
        json={"device": device_id, "model": model, "cmd": {"name": command, "value": value}},
        timeout=10.0,
    )
    response.raise_for_status()
    return response.json()


def control_light(
    device: str,
    power: bool | None = None,
    brightness: int | None = None,
    color: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Turn a paired light on/off, set brightness, or set colour. AUTO tier."""

    entry = _resolve(device)
    applied: list[str] = []

    use_lan = entry.get("transport") == "lan" and entry.get("ip")

    if power is not None:
        if use_lan:
            _lan_command(entry["ip"], "turn", {"value": 1 if power else 0})
        else:
            _cloud_command(entry["device_id"], entry.get("model", ""), "turn",
                           "on" if power else "off")
        applied.append(f"power={'on' if power else 'off'}")

    if brightness is not None:
        level = max(1, min(100, int(brightness)))

        if use_lan:
            _lan_command(entry["ip"], "brightness", {"value": level})
        else:
            _cloud_command(entry["device_id"], entry.get("model", ""), "brightness", level)
        applied.append(f"brightness={level}")

    if color is not None:
        rgb = {
            "r": max(0, min(255, int(color.get("r", 0)))),
            "g": max(0, min(255, int(color.get("g", 0)))),
            "b": max(0, min(255, int(color.get("b", 0)))),
        }

        if use_lan:
            _lan_command(entry["ip"], "colorwc", {"color": rgb, "colorTemInKelvin": 0})
        else:
            _cloud_command(entry["device_id"], entry.get("model", ""), "color", rgb)
        applied.append(f"color=rgb({rgb['r']},{rgb['g']},{rgb['b']})")

    if not applied:
        raise ValueError("Nothing to do - pass power, brightness, or color.")

    return {
        "device": entry.get("name", device),
        "transport": "lan" if use_lan else "cloud",
        "applied": applied,
    }


def build_capabilities() -> list[Capability]:
    return [
        Capability(
            name="discover_devices",
            description=(
                "Scan the local network for Govee lights and list any in Ella's "
                "cloud account. Read-only. Call this when Ella mentions her lights "
                "for the first time, or when a light she names is not paired yet."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {"timeout_seconds": {"type": "number"}},
                "required": [],
            },
            handler=discover_devices,
            summarize=lambda _: "scan for Govee devices",
        ),
        Capability(
            name="pair_device",
            description=(
                "Give Kora permission to control a discovered device, under a name "
                "Ella will use for it. Requires approval - this is the moment access "
                "is granted. Afterwards Kora controls it without asking again."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {
                    "device_id": {"type": "string"},
                    "name": {
                        "type": "string",
                        "description": "What Ella calls it, e.g. 'desk lamp'.",
                    },
                    "ip": {"type": "string"},
                    "model": {"type": "string"},
                    "transport": {"type": "string", "enum": ["lan", "cloud"]},
                },
                "required": ["device_id", "name"],
            },
            handler=pair_device,
            summarize=lambda args: f"pair '{args.get('name')}' and allow Kora to control it",
        ),
        Capability(
            name="unpair_device",
            description="Revoke Kora's access to a paired device. Requires approval.",
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {"device_id": {"type": "string"}},
                "required": ["device_id"],
            },
            handler=unpair_device,
            summarize=lambda args: f"revoke access to {args.get('device_id')}",
        ),
        Capability(
            name="list_paired_devices",
            description=(
                "List the devices Kora is allowed to control. Call this before "
                "controlling a light to resolve the name Ella used."
            ),
            tier=Tier.AUTO,
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=list_paired_devices,
            summarize=lambda _: "list paired devices",
        ),
        Capability(
            name="control_light",
            description=(
                "Turn a paired Govee light on or off, set its brightness (1-100), or "
                "set its colour. Only works for devices Ella has already paired. Use "
                "the name she uses for the light. No approval needed - pairing was "
                "the permission."
            ),
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "device": {
                        "type": "string",
                        "description": "Paired device name or id, e.g. 'desk lamp'.",
                    },
                    "power": {"type": "boolean"},
                    "brightness": {"type": "integer", "description": "1-100."},
                    "color": {
                        "type": "object",
                        "properties": {
                            "r": {"type": "integer"},
                            "g": {"type": "integer"},
                            "b": {"type": "integer"},
                        },
                        "description": "RGB values 0-255.",
                    },
                },
                "required": ["device"],
            },
            handler=control_light,
            summarize=lambda args: f"control light '{args.get('device')}'",
        ),
    ]
