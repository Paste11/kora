"""Kora's own deterministic answers - the fast path that needs no API call.

This reuses the pipeline already built in ``brain/``: corrections that
Ella taught with ``/correct`` win outright, then the intent classifier
and hand-written responders handle greetings, identity, thanks, and
farewells.

What it deliberately does **not** do is fall through to the 1.2M-parameter
local model. That model was trained on roughly 690 unique tokens; asking
it to be a JARVIS brain produces gibberish. Its slot in the architecture
is real and stays open - ``kora_os.brains.router`` will use whatever
lives here first - but until a capable local model is installed, an
unconfident answer is passed to the reasoning engine rather than faked.
"""

from __future__ import annotations

from typing import Any

from kora_os.brains.base import BrainReply, TextStream, ToolStream


class LocalKoraBrain:
    """Deterministic responders only: instant, offline, and never wrong-ish."""

    name = "local_kora"

    def __init__(self) -> None:
        self._router: Any | None = None
        self._error: str | None = None
        self._build()

    def _build(self) -> None:
        """Wire up the deterministic stages, tolerating missing pieces.

        Built defensively because this runs at startup: a broken optional
        dependency should cost Kora her fast path, not her whole GUI.
        """

        try:
            from brain.intent_classifier import classify_intent
            from learning.correction_resolver import CorrectionResolver
            from personality.profile import Personality
            from config.settings import USER_NAME

            self._classify = classify_intent
            self._resolver = CorrectionResolver()
            self._personality = Personality(user_name=USER_NAME)
            self._router = True
        except Exception as error:
            self._error = f"{type(error).__name__}: {error}"
            self._router = None

    @property
    def available(self) -> bool:
        return self._router is not None

    def _corrections(self) -> list[Any]:
        """Everything Ella has taught, if the learning store is reachable."""

        try:
            from learning.engine import LearningEngine

            return LearningEngine().list_corrections(limit=500)
        except Exception:
            return []

    async def respond(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        on_text: TextStream | None = None,
        on_tool: ToolStream | None = None,
    ) -> BrainReply | None:
        """Answer only when confident. Returns ``None`` to defer to the model."""

        if not self.available:
            return None

        stripped = message.strip()

        if not stripped:
            return None

        # A correction Ella taught always wins - that is the whole point
        # of having taught it.
        try:
            match = self._resolver.resolve(stripped, self._corrections())

            if match.matched and match.response:
                if on_text is not None:
                    await on_text(match.response)

                return BrainReply(
                    text=match.response,
                    source="correction",
                    metadata={"score": match.score, "match_type": match.match_type.value},
                )
        except Exception:
            pass

        from brain.intent_classifier import Intent

        try:
            intent_result = self._classify(stripped)
        except Exception:
            return None

        # Only the socially-obvious intents are answered locally. Anything
        # that might need to look at the machine goes to the model, which
        # has the capabilities.
        handlers = {
            Intent.GREETING: "respond_greeting",
            Intent.GOOD_MORNING: "respond_good_morning",
            Intent.THANKS: "respond_thanks",
            Intent.FAREWELL: "respond_farewell",
        }

        handler_name = handlers.get(intent_result.intent)

        if handler_name is None or intent_result.confidence < 0.7:
            return None

        try:
            import brain.responders as responders

            text = getattr(responders, handler_name)(self._personality)
        except Exception:
            return None

        if on_text is not None:
            await on_text(text)

        return BrainReply(
            text=text,
            source="intent_handler",
            metadata={
                "intent": intent_result.intent.value,
                "confidence": intent_result.confidence,
            },
        )
