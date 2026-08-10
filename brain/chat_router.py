"""The single canonical entry point for turning a user message into a reply.

Purpose
-------
Kora's chat pipeline used to be, in effect, "run the tiny model and
hope." This module makes the priority order explicit and enforced in
code: corrections win over intent handlers, intent handlers win over
memory/knowledge lookups, and the language model is only ever consulted
once nothing more confident is available.

Pipeline (in order)
--------------------
1. Normalize input.
2. Command passthrough (slash-commands are handled by the CLI before
   reaching chat; this stage just refuses to treat them as chat text).
3. Correction resolution (exact -> normalized -> fuzzy).
4. Intent classification.
5. Deterministic response handlers for high-confidence intents.
6. Memory retrieval (used by the MEMORY_QUERY handler).
7. Knowledge retrieval (used by the IDENTITY handler).
8. Ability routing (reserved for future chat-triggered missions; there
   is no chat-to-ability mapping yet, so this is a no-op today).
9. LLM fallback, only when nothing above produced a confident answer.
10. Output cleanup (``brain.response_sanitizer``).
11. Audit logging (performed by the caller, ``core.kora.Kora.chat``).

Inputs
------
A user message plus references to the already-constructed
``LearningEngine``, ``MemoryManager``, ``KnowledgeManager``,
``ChatEngine``, and ``Personality`` instances owned by ``core.kora.Kora``.

Outputs
-------
A single ``ChatResult`` describing not just the response text but
*why* it was chosen - which is what makes ``/debug`` mode meaningful.

Dependencies
------------
``learning.correction_resolver``, ``brain.intent_classifier``,
``brain.responders``, ``brain.response_sanitizer``.

Failure Modes
--------------
None expected; every stage degrades to the next rather than raising.

Future Expansion
-----------------
- Real ability routing once chat-triggered missions exist.
- Multi-turn slot filling ahead of the LLM fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from brain.intent_classifier import Intent, IntentResult, classify_intent
from brain.response_sanitizer import sanitize_response
from brain.responders import (
    respond_farewell,
    respond_good_morning,
    respond_greeting,
    respond_identity,
    respond_memory_query,
    respond_thanks,
)
from config.settings import SAFE_FALLBACK_MESSAGE, USER_NAME
from learning.correction_resolver import CorrectionMatch, CorrectionResolver
from personality.profile import Personality


class Source(str, Enum):
    """Where a chat response ultimately came from."""

    CORRECTION = "correction"
    INTENT_HANDLER = "intent_handler"
    MEMORY = "memory"
    KNOWLEDGE = "knowledge"
    ABILITY = "ability"
    MODEL_FALLBACK = "model_fallback"
    SAFE_FALLBACK = "safe_fallback"


@dataclass
class ChatResult:
    """The full, structured outcome of routing a single chat message."""

    response: str
    source: Source
    intent: Intent
    confidence: float
    correction_used: bool = False
    memory_ids_used: list[int] = field(default_factory=list)
    knowledge_entities_used: list[str] = field(default_factory=list)
    model_used: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class ChatRouter:
    """Routes a user message through Kora's deterministic-first chat pipeline."""

    def __init__(
        self,
        chat_engine: Any,
        memory: Any,
        knowledge: Any,
        learning: Any,
        personality: Personality | None = None,
        correction_resolver: CorrectionResolver | None = None,
    ) -> None:
        self.chat_engine = chat_engine
        self.memory = memory
        self.knowledge = knowledge
        self.learning = learning
        self.personality = personality or Personality(user_name=USER_NAME)
        self.correction_resolver = correction_resolver or CorrectionResolver()

    def route(self, user_message: str) -> ChatResult:
        """Turn one user message into a fully-explained ``ChatResult``."""

        stripped = user_message.strip()

        if stripped.startswith("/"):
            return ChatResult(
                response=(
                    "That looks like a command, not a chat message - the "
                    "CLI should handle it before it reaches the router."
                ),
                source=Source.SAFE_FALLBACK,
                intent=Intent.GENERAL_CHAT,
                confidence=0.0,
                metadata={"reason": "unhandled_command_passthrough"},
            )

        correction_match = self._resolve_correction(stripped)

        if correction_match.matched and correction_match.response:
            return ChatResult(
                response=correction_match.response,
                source=Source.CORRECTION,
                intent=Intent.CORRECTION_REQUEST,
                confidence=correction_match.score,
                correction_used=True,
                metadata={
                    "match_type": correction_match.match_type.value,
                    "reason": correction_match.reason,
                },
            )

        intent_result = classify_intent(stripped)

        handler_result = self._dispatch_intent(stripped, intent_result)

        if handler_result is not None:
            return handler_result

        return self._model_fallback(stripped, intent_result)

    def _resolve_correction(self, user_message: str) -> CorrectionMatch:
        corrections = self.learning.list_corrections(limit=500)
        return self.correction_resolver.resolve(user_message, corrections)

    def _dispatch_intent(
        self,
        user_message: str,
        intent_result: IntentResult,
    ) -> ChatResult | None:
        intent = intent_result.intent

        if intent == Intent.GREETING:
            return ChatResult(
                response=respond_greeting(self.personality),
                source=Source.INTENT_HANDLER,
                intent=intent,
                confidence=intent_result.confidence,
            )

        if intent == Intent.GOOD_MORNING:
            return ChatResult(
                response=respond_good_morning(self.personality),
                source=Source.INTENT_HANDLER,
                intent=intent,
                confidence=intent_result.confidence,
            )

        if intent == Intent.IDENTITY:
            response = respond_identity(self.personality, self.knowledge)
            return ChatResult(
                response=response,
                source=Source.KNOWLEDGE,
                intent=intent,
                confidence=intent_result.confidence,
            )

        if intent == Intent.MEMORY_QUERY:
            response, memory_ids = respond_memory_query(self.personality, self.memory)
            return ChatResult(
                response=response,
                source=Source.MEMORY,
                intent=intent,
                confidence=intent_result.confidence,
                memory_ids_used=memory_ids,
            )

        if intent == Intent.THANKS:
            return ChatResult(
                response=respond_thanks(self.personality),
                source=Source.INTENT_HANDLER,
                intent=intent,
                confidence=intent_result.confidence,
            )

        if intent == Intent.FAREWELL:
            return ChatResult(
                response=respond_farewell(self.personality),
                source=Source.INTENT_HANDLER,
                intent=intent,
                confidence=intent_result.confidence,
            )

        if intent == Intent.STATUS_QUERY:
            return ChatResult(
                response=(
                    f"I'm up and running, {self.personality.user_name}. "
                    "Ask for /status if you want the full breakdown."
                ),
                source=Source.INTENT_HANDLER,
                intent=intent,
                confidence=intent_result.confidence,
            )

        if intent == Intent.CORRECTION_REQUEST:
            return ChatResult(
                response=(
                    f"Teach me with /correct or /teach, {self.personality.user_name}, "
                    "and I'll use it every time this comes up."
                ),
                source=Source.INTENT_HANDLER,
                intent=intent,
                confidence=intent_result.confidence,
            )

        return None

    def _model_fallback(
        self,
        user_message: str,
        intent_result: IntentResult,
    ) -> ChatResult:
        raw_response = self.chat_engine.generate_raw(user_message)
        cleaned = sanitize_response(raw_response) if raw_response else ""

        if not cleaned:
            return ChatResult(
                response=SAFE_FALLBACK_MESSAGE,
                source=Source.SAFE_FALLBACK,
                intent=intent_result.intent,
                confidence=0.0,
            )

        self.chat_engine.history.append((user_message, cleaned))

        source = (
            Source.SAFE_FALLBACK
            if cleaned == SAFE_FALLBACK_MESSAGE
            else Source.MODEL_FALLBACK
        )

        return ChatResult(
            response=cleaned,
            source=source,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            model_used=(source == Source.MODEL_FALLBACK),
        )
