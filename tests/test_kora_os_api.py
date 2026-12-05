"""The HTTP and websocket surface: auth, approvals, and command routing.

Everything here goes through the real ``PermissionGate``, ``Hub`` and
``CapabilityRegistry``; only the brain and the routine scheduler are
stubbed, because the model and the clock are not what these tests are
about. The gate is built at ``guarded`` autonomy on purpose - at the
``trusted`` default a reversible CONFIRM capability is promoted to AUTO,
and an approval test that never asks for approval proves nothing.

The app is created without entering its lifespan, so no real memory
database, no real audit log and no Ollama connection is touched.
"""

from __future__ import annotations

import queue
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

from core.audit_log import AuditLog
from kora_os.api import auth, server
from kora_os.brains.base import BrainReply
from kora_os.capabilities import Capability, CapabilityRegistry
from kora_os.commands import ChatCommands
from kora_os.permissions.gate import PermissionGate, Tier
from learning.engine import LearningEngine
from memory.database import MemoryDatabase
from memory.manager import MemoryManager


class StubBrain:
    """Answers immediately, and records what it was asked.

    It can also drive a capability, which is how the approval round trip
    is exercised: a real model calls tools mid-reply, and a CONFIRM call
    has to raise an approval card and wait for the click before the reply
    continues.
    """

    name = "stub"

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.ollama = self
        self.registry = None
        self.tool_results: list = []

    @property
    def available(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        return {"active": "stub", "ollama": {"available": True, "model": "stub"}}

    async def unload(self) -> bool:
        return True

    async def respond(self, message, history=None, on_text=None, on_tool=None):
        self.messages.append(message)
        text = "stub reply"

        if self.registry is not None and "confirm thing" in message:
            if on_tool is not None:
                await on_tool("confirm_action", {"thing": "the door"}, "started")

            result = await self.registry.invoke("confirm_action", {"thing": "the door"})
            self.tool_results.append(result)
            text = f"ok={result.ok} asked_user={result.asked_user} error={result.error}"

            if on_tool is not None:
                await on_tool("confirm_action", {"thing": "the door"}, "finished")

        if on_text is not None:
            await on_text(text)

        return BrainReply(text=text, source="stub", model_used=True)


class StubRoutines:
    """No scheduler, no timers, just the three calls the server makes."""

    def __init__(self) -> None:
        self.last_results: list[Any] = []
        self.ran = 0

    def add_listener(self, listener) -> None:
        pass

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def run_once(self) -> int:
        self.ran += 1
        return self.ran


class FakeKora:
    def __init__(self, workspace) -> None:
        self.audit = AuditLog(workspace / "logs")
        self.hub = server.Hub()

        self.gate = PermissionGate(audit=self.audit, autonomy="guarded")
        self.gate.set_confirm_callback(self.hub.request_approval)

        self.registry = CapabilityRegistry(self.gate)
        self.performed: list[dict[str, Any]] = []

        def handler(thing: str) -> dict[str, Any]:
            self.performed.append({"thing": thing})
            return {"done": thing}

        self.registry.register(
            Capability(
                name="confirm_action",
                description="Test capability that must be approved.",
                tier=Tier.CONFIRM,
                input_schema={
                    "type": "object",
                    "properties": {"thing": {"type": "string"}},
                    "required": ["thing"],
                },
                handler=handler,
                summarize=lambda arguments: f"act on {arguments.get('thing', '?')}",
            )
        )

        self.registry.register(
            Capability(
                name="free_action",
                description="Test capability that runs without asking.",
                tier=Tier.AUTO,
                input_schema={"type": "object", "properties": {}},
                handler=lambda: {"ok": True},
            )
        )

        self.memory = MemoryManager(
            database=MemoryDatabase(workspace / "memory.db"),
            audit_log=self.audit,
        )
        self.commands = ChatCommands(
            memory=self.memory,
            learning=LearningEngine(
                dataset_directory=workspace / "corrections",
                audit_log=self.audit,
            ),
            audit=self.audit,
        )

        self.brain = StubBrain()
        self.brain.registry = self.registry
        self.routines = StubRoutines()
        self.history: list[dict[str, Any]] = []

    def trim_history(self, max_turns: int = 40) -> None:
        if len(self.history) > max_turns:
            self.history = self.history[-max_turns:]


class WsReader:
    """Reads websocket events on a thread so a test can bound every wait.

    ``receive_json`` blocks forever when the server says nothing, and a
    hanging test is worse than a failing one.
    """

    def __init__(self, websocket) -> None:
        self.websocket = websocket
        self.events: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        try:
            while True:
                self.events.put(self.websocket.receive_json())
        except Exception:
            self.events.put(None)

    def next(self, timeout: float = 5.0) -> dict[str, Any]:
        event = self.events.get(timeout=timeout)

        assert event is not None, "websocket closed before the expected event"

        return event

    def until(self, kind: str, timeout: float = 5.0) -> dict[str, Any]:
        seen: list[str] = []

        while True:
            event = self.next(timeout)
            seen.append(str(event.get("type")))

            if event.get("type") == kind:
                return event

            assert len(seen) < 40, f"never saw {kind!r}, only {seen}"


@pytest.fixture()
def api(tmp_path, monkeypatch):
    """The real app, with its stores and brain redirected away from the machine."""

    monkeypatch.setattr(auth, "AGENT_TOKEN_FILE", tmp_path / "agent_token.txt")

    fake = FakeKora(tmp_path)
    monkeypatch.setattr(server, "kora", fake)

    # No context manager: entering one would run the lifespan and build a
    # real KoraOS against real databases and the real Ollama server.
    return TestClient(server.app), fake


def token() -> str:
    return auth.load_or_create_token()


def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {token()}"}


# --- token rejection ---------------------------------------------------


def test_chat_rejects_a_missing_token(api) -> None:
    client, fake = api

    response = client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 401
    assert fake.brain.messages == []


def test_chat_rejects_a_wrong_token(api) -> None:
    client, fake = api

    response = client.post(
        "/api/chat",
        json={"message": "hello"},
        headers={"Authorization": "Bearer kora_not_the_real_one"},
    )

    assert response.status_code == 401
    assert fake.brain.messages == []


def test_chat_accepts_the_stored_token(api) -> None:
    client, fake = api

    response = client.post(
        "/api/chat",
        json={"message": "hello"},
        headers=auth_headers(),
    )

    assert response.status_code == 200
    assert response.json()["source"] == "stub"
    assert fake.brain.messages == ["hello"]


def test_chat_requires_a_message(api) -> None:
    client, _ = api

    response = client.post("/api/chat", json={"message": "  "}, headers=auth_headers())

    assert response.status_code == 400


@pytest.mark.parametrize(
    "path",
    ["/api/capabilities", "/api/audit", "/api/capability/confirm_action"],
)
def test_every_other_api_route_requires_the_token(api, path: str) -> None:
    client, _ = api

    response = (
        client.get(path)
        if not path.startswith("/api/capability/")
        else client.post(path, json={"thing": "x"})
    )

    assert response.status_code == 401


def test_status_is_open_because_the_window_has_no_token_yet(api) -> None:
    client, _ = api

    response = client.get("/api/status")

    assert response.status_code == 200
    assert response.json()["brains"]["active"] == "stub"


# --- command routing ---------------------------------------------------


def test_command_over_http_never_reaches_the_brain(api) -> None:
    client, fake = api

    response = client.post(
        "/api/chat",
        json={"message": "/help"},
        headers=auth_headers(),
    )

    payload = response.json()

    assert payload["source"] == "command"
    assert payload["model_used"] is False
    assert payload["metadata"]["command"] == "/help"
    assert fake.brain.messages == []
    # An instruction is not a turn, so it stays out of the conversation.
    assert fake.history == []


def test_remember_and_recall_work_over_http(api) -> None:
    client, fake = api

    saved = client.post(
        "/api/chat",
        json={"message": "/remember Workshop | The drill is in the blue drawer"},
        headers=auth_headers(),
    ).json()

    found = client.post(
        "/api/chat",
        json={"message": "/recall drill"},
        headers=auth_headers(),
    ).json()

    assert saved["text"].startswith("Saved memory #")
    assert "blue drawer" in found["text"]
    assert fake.memory.count() == 1


def test_ordinary_message_is_added_to_history(api) -> None:
    client, fake = api

    client.post("/api/chat", json={"message": "hello"}, headers=auth_headers())

    assert [turn["role"] for turn in fake.history] == ["user", "assistant"]


# --- websocket chat ----------------------------------------------------


def test_websocket_greets_with_its_state(api) -> None:
    client, _ = api

    with client.websocket_connect("/ws") as websocket:
        ready = WsReader(websocket).next()

    assert ready["type"] == "ready"
    assert ready["brains"]["active"] == "stub"
    assert "confirm_action" in ready["capabilities"]


def test_websocket_chat_streams_a_reply(api) -> None:
    client, fake = api

    with client.websocket_connect("/ws") as websocket:
        reader = WsReader(websocket)
        reader.next()

        websocket.send_json({"type": "chat", "message": "hello"})

        start = reader.until("reply_start")
        delta = reader.until("reply_delta")
        end = reader.until("reply_end")

    assert start["type"] == "reply_start"
    assert delta["text"] == "stub reply"
    assert end["source"] == "stub"
    assert fake.brain.messages == ["hello"]


def test_websocket_command_is_answered_without_the_model(api) -> None:
    client, fake = api

    with client.websocket_connect("/ws") as websocket:
        reader = WsReader(websocket)
        reader.next()

        websocket.send_json({"type": "chat", "message": "/nonsense"})

        reader.until("reply_start")
        delta = reader.until("reply_delta")
        end = reader.until("reply_end")

    assert "/remember" in delta["text"]
    assert end["source"] == "command"
    assert end["model_used"] is False
    assert fake.brain.messages == []


def test_unknown_approval_response_does_not_end_the_session(api) -> None:
    client, fake = api

    with client.websocket_connect("/ws") as websocket:
        reader = WsReader(websocket)
        reader.next()

        websocket.send_json({
            "type": "approval_response",
            "request_id": "not-a-real-request",
            "approved": True,
        })
        websocket.send_json({"type": "chat", "message": "still here"})

        end = reader.until("reply_end")

    assert end["text"] == "stub reply"
    assert fake.brain.messages == ["still here"]


def test_routine_now_runs_the_scheduler(api) -> None:
    client, fake = api

    with client.websocket_connect("/ws") as websocket:
        reader = WsReader(websocket)
        reader.next()

        websocket.send_json({"type": "routine_now"})
        websocket.send_json({"type": "chat", "message": "after"})
        reader.until("reply_end")

    assert fake.routines.ran == 1


# --- the CONFIRM-tier approval round trip ------------------------------


def test_approving_a_confirm_capability_runs_it(api) -> None:
    client, fake = api

    with client.websocket_connect("/ws") as websocket:
        reader = WsReader(websocket)
        reader.next()

        # The GUI's own path: a reply that calls a CONFIRM capability
        # blocks mid-turn until the card is answered.
        websocket.send_json({"type": "chat", "message": "confirm thing please"})

        prompt = reader.until("approval_request", timeout=10)

        assert prompt["capability"] == "confirm_action"
        assert prompt["tier"] == "confirm"
        assert prompt["summary"] == "act on the door"

        websocket.send_json({
            "type": "approval_response",
            "request_id": prompt["request_id"],
            "approved": True,
        })

        end = reader.until("reply_end", timeout=10)

    assert "ok=True" in end["text"]
    assert "asked_user=True" in end["text"]
    assert fake.performed == [{"thing": "the door"}]


def test_declining_a_confirm_capability_refuses_it(api) -> None:
    client, fake = api

    with client.websocket_connect("/ws") as websocket:
        reader = WsReader(websocket)
        reader.next()

        websocket.send_json({"type": "chat", "message": "confirm thing please"})

        prompt = reader.until("approval_request", timeout=10)

        websocket.send_json({
            "type": "approval_response",
            "request_id": prompt["request_id"],
            "approved": False,
        })

        end = reader.until("reply_end", timeout=10)

    assert "ok=False" in end["text"]
    assert "asked_user=True" in end["text"]
    assert "declined" in end["text"]
    assert fake.performed == []


def test_confirm_capability_is_refused_when_no_window_is_open(api) -> None:
    client, fake = api

    response = client.post(
        "/api/capability/confirm_action",
        json={"thing": "the door"},
        headers=auth_headers(),
    )

    payload = response.json()

    assert payload["ok"] is False
    # Nobody was asked, and the audit trail must not claim otherwise.
    assert payload["asked_user"] is False
    assert "no window is open" in payload["error"]
    assert fake.performed == []


def test_auto_capability_runs_without_asking(api) -> None:
    client, fake = api

    response = client.post(
        "/api/capability/free_action",
        json={},
        headers=auth_headers(),
    )

    payload = response.json()

    assert payload["ok"] is True
    assert payload["asked_user"] is False
    assert payload["tier"] == "auto"


def test_audit_reaches_the_window_after_a_refusal(api) -> None:
    client, fake = api

    client.post(
        "/api/capability/confirm_action",
        json={"thing": "the door"},
        headers=auth_headers(),
    )

    entries = client.get("/api/audit", headers=auth_headers()).json()["entries"]

    assert any(
        entry["action"] == "confirm_action" and entry["status"] == "denied"
        for entry in entries
    )
