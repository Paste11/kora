"""Deterministic first, Ollama second, and nothing paid anywhere.

This file used to test a fallback between two reasoning engines, one of
which cost money. Kora is free-only now: one engine, and when it is down
the reply names the command that fixes it instead of degrading into a
paid one.
"""

from __future__ import annotations

import asyncio

from kora_os.brains.base import BrainReply
from kora_os.brains.router import BrainRouter


class _Stub:
    """A stand-in for the Ollama engine."""

    def __init__(self, available, reply=None, reason=None):
        self.name = "ollama"
        self.available = available
        self.model = "stub-model"
        self.unavailable_reason = reason
        self._reply = reply
        self.calls = 0

    async def respond(self, message, history=None, on_text=None, on_tool=None):
        self.calls += 1
        return self._reply


class _Local:
    """Never confident unless told otherwise, like the real deterministic stage."""

    name = "local"
    available = True

    def __init__(self, answer=None):
        self.answer = answer
        self.calls = 0

    async def respond(self, message, history=None, on_text=None, on_tool=None):
        self.calls += 1

        if self.answer is None:
            return None

        return BrainReply(text=self.answer, source="correction")


def _router(ollama, local=None):
    router = BrainRouter.__new__(BrainRouter)
    router.local = local or _Local()
    router.ollama = ollama
    return router


def test_a_taught_answer_wins_and_the_model_is_never_called():
    local = _Local("Morning, Ella.")
    ollama = _Stub(True, BrainReply(text="from ollama", source="ollama"))

    reply = asyncio.run(_router(ollama, local).respond("good morning"))

    assert reply.text == "Morning, Ella."
    assert ollama.calls == 0


def test_ollama_answers_when_the_deterministic_stage_defers():
    ollama = _Stub(True, BrainReply(text="from ollama", source="ollama"))

    reply = asyncio.run(_router(ollama).respond("tell me something"))

    assert reply.text == "from ollama"
    assert ollama.calls == 1


def test_an_absent_engine_says_what_to_run():
    absent = _Stub(
        False,
        reason=(
            "Ollama is running but 'qwen2.5:3b' is not pulled. "
            "Run: ollama pull qwen2.5:3b"
        ),
    )

    reply = asyncio.run(_router(absent).respond("hello there"))

    assert reply.source == "error"
    assert "ollama pull" in reply.text
    assert absent.calls == 0


def test_an_engine_error_is_passed_through_unchanged():
    """Ollama's own message names the fix; rewriting it would lose that."""

    broken = _Stub(
        True, BrainReply(text="My local model errored: ConnectError.", source="error")
    )

    reply = asyncio.run(_router(broken).respond("hi"))

    assert reply.source == "error"
    assert "ConnectError" in reply.text


def test_the_pill_shows_the_model_that_is_answering():
    assert _router(_Stub(True)).active_brain_label() == "stub-model"


def test_the_pill_says_offline_when_the_engine_is_down():
    assert _router(_Stub(False, reason="no ollama")).active_brain_label() == "offline"


def test_there_is_no_paid_engine_left_in_the_router():
    """The point of the change: no Claude, no Anthropic, no key to supply."""

    status = _router(_Stub(True)).status()

    assert set(status) == {"active", "local_responders", "ollama"}
    assert "claude" not in status
    assert "anthropic" not in repr(status).lower()
