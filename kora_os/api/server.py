"""One FastAPI app: the GUI's backend and the agent API, on the same port.

Keeping them in one process is deliberate. The endpoints an external
agent attaches to are the same ones the GUI drives, so there is no second
implementation to drift - and an external agent's CONFIRM-tier actions
surface as approval cards in Ella's window, exactly like her own do.

Bound to loopback. See kora_os.settings.HOST for why that is not
negotiable here.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from core.audit_log import AuditLog
from kora_os.api import auth
from kora_os.brains.base import BrainReply
from kora_os.brains.router import BrainRouter
from kora_os.capabilities import build_registry
from kora_os.commands import ChatCommands
from kora_os.permissions.gate import PermissionGate, PermissionRequest
from kora_os.routines import RoutineRunner
from kora_os.settings import GUI_DIRECTORY, ensure_runtime_directories
from memory.manager import MemoryManager


class Hub:
    """Tracks live GUI connections and the approvals they owe."""

    def __init__(self) -> None:
        self.connections: list[WebSocket] = []
        self._pending: dict[str, asyncio.Future[bool]] = {}

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.connections:
            self.connections.remove(websocket)

        # Anything waiting on a window that just closed can never be
        # answered - fail those closed rather than hanging forever.
        for request_id, future in list(self._pending.items()):
            if not future.done():
                future.set_result(False)

            self._pending.pop(request_id, None)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        for websocket in list(self.connections):
            try:
                await websocket.send_json(payload)
            except Exception:
                self.disconnect(websocket)

    async def request_approval(self, request: PermissionRequest) -> bool | None:
        """Show an approval card in the GUI and wait for Ella to answer.

        ``None`` means nobody was asked: there was no window to ask in.
        That is different from a refusal, and the gate records it as
        unasked so the audit trail never says Ella declined something she
        never saw.
        """

        if not self.connections:
            # No window open means nobody can consent. Fail closed.
            return None

        request_id = str(uuid.uuid4())
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future

        await self.broadcast({
            "type": "approval_request",
            "request_id": request_id,
            **request.as_prompt(),
        })

        try:
            # No timeout: Ella may be away from the desk, and silently
            # timing out into a "no" would be indistinguishable from her
            # declining. The request stays visible until answered or the
            # window closes.
            return await future
        finally:
            self._pending.pop(request_id, None)

    def resolve_approval(self, request_id: str, approved: bool) -> None:
        future = self._pending.get(request_id)

        if future is not None and not future.done():
            future.set_result(approved)


class KoraOS:
    """Everything wired together, held for the lifetime of the process."""

    def __init__(self) -> None:
        ensure_runtime_directories()

        self.audit = AuditLog()
        self.hub = Hub()
        self.gate = PermissionGate(audit=self.audit)
        self.gate.set_confirm_callback(self.hub.request_approval)
        self.registry = build_registry(self.gate)

        # One memory store for the whole process: the model reads it to
        # answer, and /remember writes to it. Two instances would be two
        # connections to the same file with no benefit.
        self.memory = MemoryManager(audit_log=self.audit)
        self.brain = BrainRouter(self.registry, memory=self.memory)
        self.commands = ChatCommands(memory=self.memory, audit=self.audit)
        self.routines = RoutineRunner(audit=self.audit)
        self.history: list[dict[str, Any]] = []

        self.routines.add_listener(self._on_routine_results)

    async def _on_routine_results(self, results: list[Any]) -> None:
        await self.hub.broadcast({
            "type": "routine_results",
            "results": [result.as_dict() for result in results],
        })

    def trim_history(self, max_turns: int = 40) -> None:
        """Bound the conversation so a long session cannot grow unbounded."""

        if len(self.history) > max_turns:
            self.history = self.history[-max_turns:]


kora: KoraOS | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global kora

    kora = KoraOS()
    kora.routines.start()

    token = auth.load_or_create_token()
    print("=" * 60)
    print("KORA OS")
    print("=" * 60)
    print(f"Agent token: {token}")
    print(f"Token file:  {auth.AGENT_TOKEN_FILE}")
    print("=" * 60)

    try:
        yield
    finally:
        await kora.routines.stop()

        # Hand the local model's RAM back on the way out. Without this,
        # closing Kora leaves Ollama holding several GB until its own
        # keep-alive timer expires - which on a 15.6 GB machine is the
        # difference between "closed" and "actually closed".
        try:
            await kora.brain.ollama.unload()
        except Exception:
            pass


app = FastAPI(title="Kora OS", lifespan=lifespan)


def require_token(authorization: str | None = Header(default=None)) -> None:
    """Bearer-token auth for the agent API. The GUI uses the websocket."""

    presented = None

    if authorization and authorization.lower().startswith("bearer "):
        presented = authorization[7:]

    if not auth.verify(presented):
        raise HTTPException(status_code=401, detail="Invalid or missing agent token.")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(GUI_DIRECTORY / "index.html")


@app.get("/api/status")
async def status() -> JSONResponse:
    """Unauthenticated: the GUI needs this before it has a token."""

    assert kora is not None

    return JSONResponse({
        "brains": kora.brain.status(),
        "capabilities": kora.registry.names(),
        "routines": [result.as_dict() for result in kora.routines.last_results],
    })


@app.get("/api/capabilities", dependencies=[Depends(require_token)])
async def capabilities() -> JSONResponse:
    assert kora is not None
    return JSONResponse({"tools": kora.registry.tool_definitions()})


@app.post("/api/capability/{name}", dependencies=[Depends(require_token)])
async def invoke_capability(name: str, arguments: dict[str, Any]) -> JSONResponse:
    """Let an attached agent call one capability directly.

    Still gated: a CONFIRM-tier call made through this endpoint raises an
    approval card in Ella's window and blocks until she answers.
    """

    assert kora is not None

    result = await kora.registry.invoke(name, arguments)

    return JSONResponse({
        "ok": result.ok,
        "content": result.content,
        "error": result.error,
        "tier": result.tier,
        "asked_user": result.asked_user,
    })


@app.post("/api/chat", dependencies=[Depends(require_token)])
async def chat(payload: dict[str, Any]) -> JSONResponse:
    """Talk to Kora as an attached agent, without the GUI."""

    assert kora is not None

    message = str(payload.get("message", "")).strip()

    if not message:
        raise HTTPException(status_code=400, detail="message is required")

    # Commands change what Kora knows, so they are answered here rather
    # than sent to the model as a prompt. They are not appended to the
    # conversation history either: an instruction is not a turn.
    command = kora.commands.handle(message)

    if command is not None:
        return JSONResponse(command.as_reply())

    reply = await kora.brain.respond(message, history=kora.history)

    kora.history.append({"role": "user", "content": message})
    kora.history.append({"role": "assistant", "content": reply.text})
    kora.trim_history()

    return JSONResponse(reply.as_dict())


@app.get("/api/audit", dependencies=[Depends(require_token)])
async def audit_trail(limit: int = 40) -> JSONResponse:
    assert kora is not None
    return JSONResponse({"entries": kora.audit.read_recent(limit=limit)})


async def run_chat_turn(websocket: WebSocket, kora_os: KoraOS, message: str) -> None:
    """Answer one message on the socket, including anything it has to ask.

    This runs as its own task rather than inline, and the reason is the
    approval path: a CONFIRM-tier call inside a reply blocks until Ella
    answers, and her answer arrives as the next message on this same
    socket. Awaiting the turn inline deadlocks - the card is shown, she
    clicks approve, and nothing is reading the click. That deadlock is
    why this function exists instead of a few more lines in the loop.
    """

    # Same rule as /api/chat: commands are answered before the brain is
    # consulted, and never become conversation turns.
    command = kora_os.commands.handle(message)

    if command is not None:
        await websocket.send_json({"type": "reply_start"})
        await websocket.send_json({"type": "reply_delta", "text": command.text})
        await websocket.send_json({"type": "reply_end", **command.as_reply()})
        return

    await websocket.send_json({"type": "reply_start"})

    async def on_text(chunk: str) -> None:
        await websocket.send_json({"type": "reply_delta", "text": chunk})

    async def on_tool(name: str, arguments: dict[str, Any], phase: str) -> None:
        await websocket.send_json({
            "type": "tool_activity",
            "name": name,
            "phase": phase,
            "arguments": arguments,
        })

    try:
        reply = await kora_os.brain.respond(
            message,
            history=kora_os.history,
            on_text=on_text,
            on_tool=on_tool,
        )
    except Exception as error:
        # A failed turn costs the reply, not the window.
        reply = BrainReply(
            text=f"That turn failed: {type(error).__name__}: {error}",
            source="error",
        )

    kora_os.history.append({"role": "user", "content": message})
    kora_os.history.append({"role": "assistant", "content": reply.text})
    kora_os.trim_history()

    await websocket.send_json({"type": "reply_end", **reply.as_dict()})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """The GUI's channel: chat in, streamed text and approval cards out."""

    assert kora is not None

    await kora.hub.connect(websocket)
    turn: asyncio.Task[None] | None = None

    try:
        await websocket.send_json({
            "type": "ready",
            "brains": kora.brain.status(),
            "capabilities": kora.registry.names(),
        })

        while True:
            payload = await websocket.receive_json()
            kind = payload.get("type")

            if kind == "approval_response":
                kora.hub.resolve_approval(
                    payload.get("request_id", ""),
                    bool(payload.get("approved")),
                )
                continue

            if kind == "routine_now":
                await kora.routines.run_once()
                continue

            if kind != "chat":
                continue

            message = str(payload.get("message", "")).strip()

            if not message:
                continue

            if turn is not None and not turn.done():
                # One turn at a time: two overlapping replies would
                # interleave their text into a single bubble.
                busy = "I am still working on your last message - one moment."
                await websocket.send_json({"type": "reply_start"})
                await websocket.send_json({"type": "reply_delta", "text": busy})
                await websocket.send_json({
                    "type": "reply_end",
                    "text": busy,
                    "source": "busy",
                    "model_used": False,
                    "tool_calls": [],
                    "metadata": {},
                })
                continue

            turn = asyncio.create_task(run_chat_turn(websocket, kora, message))

    except WebSocketDisconnect:
        kora.hub.disconnect(websocket)
    except Exception:
        kora.hub.disconnect(websocket)
    finally:
        if turn is not None and not turn.done():
            turn.cancel()


# Static assets live under /static so they cannot shadow the API routes.
if GUI_DIRECTORY.exists():
    app.mount("/static", StaticFiles(directory=str(GUI_DIRECTORY)), name="static")


def main() -> None:
    import uvicorn

    from kora_os.settings import HOST, PORT

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
