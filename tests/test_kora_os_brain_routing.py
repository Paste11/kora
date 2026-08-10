"""The router must fall back on *failure*, not just on absence.

Motivating bug: an API key with no credit reports available=True and then
fails every message. If the router only checked availability, Kora would
sit dead with a perfectly good local model right beside her.
"""

from __future__ import annotations

import asyncio

from kora_os.brains.base import BrainReply


class _Stub:
    def __init__(self, name, available, reply=None, reason=None):
        self.name = name
        self.available = available
        self.model = f"{name}-model"
        self.unavailable_reason = reason
        self._reply = reply
        self.calls = 0

    async def respond(self, message, history=None, on_text=None, on_tool=None):
        self.calls += 1
        return self._reply


def _router(first, second, preference="claude"):
    from kora_os.brains.router import BrainRouter

    router = BrainRouter.__new__(BrainRouter)
    router.local = _NoLocal()
    router.claude = first
    router.ollama = second
    router.preference = preference
    return router


class _NoLocal:
    name = "local"
    available = True

    async def respond(self, message, history=None, on_text=None, on_tool=None):
        return None  # never confident, always defers


def test_working_preferred_brain_is_used():
    good = _Stub("claude", True, BrainReply(text="from claude", source="claude"))
    other = _Stub("ollama", True, BrainReply(text="from ollama", source="ollama"))

    reply = asyncio.run(_router(good, other).respond("hi"))

    assert reply.text == "from claude"
    assert other.calls == 0


def test_falls_back_when_preferred_brain_errors():
    """Available but broken - the no-credit case."""

    broken = _Stub("claude", True, BrainReply(text="out of credit", source="error"))
    working = _Stub("ollama", True, BrainReply(text="from ollama", source="ollama"))

    reply = asyncio.run(_router(broken, working).respond("hi"))

    assert reply.text == "from ollama"
    assert broken.calls == 1
    assert working.calls == 1


def test_falls_back_when_preferred_brain_is_absent():
    absent = _Stub("claude", False, reason="no key")
    working = _Stub("ollama", True, BrainReply(text="from ollama", source="ollama"))

    reply = asyncio.run(_router(absent, working).respond("hi"))

    assert reply.text == "from ollama"
    assert absent.calls == 0


def test_local_preference_tries_ollama_first():
    claude = _Stub("claude", True, BrainReply(text="from claude", source="claude"))
    ollama = _Stub("ollama", True, BrainReply(text="from ollama", source="ollama"))

    reply = asyncio.run(_router(claude, ollama, preference="local").respond("hi"))

    assert reply.text == "from ollama"
    assert claude.calls == 0


def test_both_broken_reports_every_reason():
    broken = _Stub("claude", True, BrainReply(text="out of credit", source="error"))
    absent = _Stub("ollama", False, reason="ollama not installed")

    reply = asyncio.run(_router(broken, absent).respond("hi"))

    assert reply.source == "error"
    assert "out of credit" in reply.text
    assert "not installed" in reply.text


def test_active_label_prefers_a_working_engine():
    from kora_os.brains.router import BrainRouter

    router = BrainRouter.__new__(BrainRouter)
    router.local = _NoLocal()
    router.claude = _Stub("claude", False, reason="no key")
    router.ollama = _Stub("ollama", True)
    router.preference = "claude"

    # Claude is unavailable, so the pill must show the local model
    # rather than reading "offline" while Ollama is running fine.
    assert router.active_brain_label() == "ollama-model"
