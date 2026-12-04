"""Slash commands handled inside Kora's chat, not by the model.

The CLI has had ``/teach``, ``/correct``, ``/remember`` and ``/recall``
from the start; the window had no way to reach them, which left the one
loop that makes Kora *yours* available only to someone sitting at a
terminal. This module is that same set of commands for the chat box.

Commands are handled before the brain is consulted, for the same reason a
taught correction beats generated text: ``/teach x | y`` is an
instruction, not a prompt, and must never be answered by a model's guess
at what it means.

The formats are the CLI's, deliberately - two descriptions of one syntax
is how they drift apart. The CLI keeps its own copy because it prints
through ``core.kora.Kora``; both write to the same stores, so a
correction taught in either place is used by both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.audit_log import AuditLog
from learning.engine import LearningEngine
from memory.manager import MemoryManager

COMMAND_NAMES: tuple[str, ...] = (
    "/help",
    "/teach",
    "/correct",
    "/remember",
    "/recall",
)

HELP_TEXT = """\
Commands:

/teach trigger | response
    Answer "trigger" with exactly "response", from now on.

/correct situation | wrong answer | correct answer | lesson
    Teach a correction with the reasoning recorded too.

/remember subject | information
    Save a persistent memory. It is put in front of the model when it is
    relevant to what she is asked, and the same fact is not stored twice.

/recall search words
    Search persistent memory. Individual words match on their own, so
    "drive cable" finds a memory containing either word.

/help
    Show this list.

Anything else is a chat message and goes to Kora's brain.
""".strip()

_REMEMBER_USAGE = "Usage: /remember subject | information"

_RECALL_USAGE = "Usage: /recall search words"

_TEACH_USAGE = (
    "Usage:\n"
    "/teach trigger | response\n"
    "Example:\n"
    "/teach hello | Hi Ella. How are you today?"
)

_CORRECT_USAGE = (
    "Usage:\n"
    "/correct situation | wrong answer | correct answer | lesson\n"
    "Example:\n"
    "/correct hello | hi | Hi Ella. How are you today? | "
    "Respond warmly to hello."
)

_UNKNOWN_COMMAND = (
    "I do not know that command. Available: /help, /teach, /correct, "
    "/remember, /recall."
)


@dataclass(frozen=True)
class CommandResult:
    """What a command answered, in the shape the chat transport expects."""

    command: str
    text: str

    def as_reply(self) -> dict[str, Any]:
        """The same envelope a BrainReply produces, so the GUI needs no changes."""

        return {
            "text": self.text,
            "source": "command",
            "model_used": False,
            "tool_calls": [],
            "metadata": {"command": self.command},
        }


class ChatCommands:
    """The part of Kora the chat box can drive directly.

    Deliberately small: these are the commands that change what Kora
    *knows*, so they have to be reachable from the window she is actually
    used from. Everything else stays a conversation.
    """

    def __init__(
        self,
        memory: MemoryManager | None = None,
        learning: LearningEngine | None = None,
        audit: AuditLog | None = None,
    ) -> None:
        self.audit = audit or AuditLog()
        self.memory = memory or MemoryManager(audit_log=self.audit)
        self.learning = learning or LearningEngine(audit_log=self.audit)

    @staticmethod
    def is_command(message: str) -> bool:
        return message.lstrip().startswith("/")

    def handle(self, message: str) -> CommandResult | None:
        """Answer a command, or ``None`` when this is ordinary chat."""

        text = message.strip()

        if not self.is_command(text):
            return None

        head, _, remainder = text.partition(" ")
        command = head.lower()
        value = remainder.strip()

        if command == "/help":
            return CommandResult(command, HELP_TEXT)

        if command == "/remember":
            return self._remember(command, value)

        if command == "/recall":
            return self._recall(command, value)

        if command == "/teach":
            return self._teach(command, value)

        if command == "/correct":
            return self._correct(command, value)

        return CommandResult(command, _UNKNOWN_COMMAND)

    # --- the four commands --------------------------------------------

    def _remember(self, command: str, value: str) -> CommandResult:
        parts = [part.strip() for part in value.split("|", maxsplit=1)]

        if len(parts) != 2 or not parts[0] or not parts[1]:
            return CommandResult(command, _REMEMBER_USAGE)

        subject, information = parts

        try:
            existing = self.memory.find_duplicate(subject, information)
        except Exception:
            existing = None

        if existing is not None:
            # Storing the same fact twice makes retrieval noisier
            # without making it better, so say so and keep the one
            # that is already there.
            return CommandResult(
                command, f'I already knew that - memory #{existing["id"]}.'
            )

        try:
            memory = self.memory.remember(
                subject=subject,
                content=information,
                memory_type="fact",
                importance=7,
            )
        except Exception as error:  # a locked database must not kill the socket
            return CommandResult(
                command, f"That did not save: {type(error).__name__}: {error}"
            )

        return CommandResult(command, f"Saved memory #{memory['id']}.")

    def _recall(self, command: str, value: str) -> CommandResult:
        if not value:
            return CommandResult(command, _RECALL_USAGE)

        try:
            memories = self.memory.recall(query=value, limit=10)
        except Exception as error:
            return CommandResult(
                command, f"That search failed: {type(error).__name__}: {error}"
            )

        if not memories:
            return CommandResult(command, "I found no matching memories.")

        lines = ["I found:"]

        for memory in memories:
            lines.append(
                f"  #{memory['id']} [{memory['memory_type']}] {memory['content']}"
            )

        return CommandResult(command, "\n".join(lines))

    def _teach(self, command: str, value: str) -> CommandResult:
        parts = [part.strip() for part in value.split("|", maxsplit=1)]

        if len(parts) != 2 or not parts[0] or not parts[1]:
            return CommandResult(command, _TEACH_USAGE)

        trigger, response = parts

        try:
            # Only what was typed. /teach knows the right answer and
            # nothing about a wrong one, so those fields stay empty
            # rather than being filled with text she never said.
            self.learning.learn_correction(
                situation=trigger,
                corrected_response=response,
            )
        except Exception as error:
            return CommandResult(
                command, f"That did not save: {type(error).__name__}: {error}"
            )

        return CommandResult(
            command, f'Got it. I\'ll answer "{trigger}" with that from now on.'
        )

    def _correct(self, command: str, value: str) -> CommandResult:
        parts = [part.strip() for part in value.split("|")]

        if len(parts) != 4:
            return CommandResult(
                command,
                f"{_CORRECT_USAGE}\n(Received {len(parts)} field(s), need 4.)",
            )

        situation, incorrect_response, corrected_response, lesson = parts

        # /correct asks for all four, so it still refuses a blank
        # wrong answer instead of quietly storing a half correction.
        if not situation or not incorrect_response or not corrected_response:
            return CommandResult(
                command,
                f"{_CORRECT_USAGE}\n"
                "(Situation, wrong answer and correct answer cannot be empty.)",
            )

        try:
            self.learning.learn_correction(
                situation=situation,
                incorrect_response=incorrect_response,
                corrected_response=corrected_response,
                lesson=lesson,
            )
        except Exception as error:
            return CommandResult(
                command, f"That did not save: {type(error).__name__}: {error}"
            )

        return CommandResult(
            command,
            "Correction saved. I will use it immediately and include it in "
            "my future training corpus.",
        )
