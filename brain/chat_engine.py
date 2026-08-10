"""The LLM fallback stage of Kora's chat pipeline.

Purpose
-------
``ChatEngine`` used to be treated as the entire chat system. It is now
explicitly the *last resort*: ``brain.chat_router.ChatRouter`` only
calls into it when corrections, intent handlers, memory, and knowledge
have nothing confident to offer. Because of that, this module now
focuses purely on making the tiny local model's raw generations as
safe and coherent as possible, and refusing to show Ella garbage.

Responsibilities
-----------------
- Build a bounded prompt from recent history and any memory context.
- Generate text with repetition penalty, no-repeat n-gram blocking,
  top-k sampling, and temperature control.
- Stop generation at configured stop sequences (or the tokenizer's
  ``[EOS]`` token, if present).
- Strip the prompt out of the decoded output robustly.
- Reject output that is not usable (too short, too repetitive, mostly
  non-alphabetic) and return an honest safe-fallback message instead
  of pretending bad output is fine.

Inputs
------
A user message (and, for the standalone ``respond`` method, direct
access to corrections for backward-compatible callers that do not go
through ``ChatRouter``).

Outputs
-------
Plain response strings.

Dependencies
------------
``torch``, ``tokenizers``, ``brain.architecture.Kora``,
``learning.correction_resolver`` (for the standalone ``respond`` path),
``config.settings`` (generation safeguards),
``personality.profile.Personality``.

Failure Modes
--------------
- Falls back to ``config.settings.SAFE_FALLBACK_MESSAGE`` whenever
  generated output fails validation, rather than raising or emitting
  unusable text.

Future Expansion
-----------------
- Swap in a larger/better local model without changing the public
  interface (``generate_raw`` / ``respond``).
"""

from __future__ import annotations

import re
from typing import Any

import torch
from tokenizers import Tokenizer

from brain.architecture import Kora
from config.settings import (
    CONTEXT_LENGTH,
    GENERATION_STOP_SEQUENCES,
    MAX_IDENTICAL_TOKEN_RUN,
    MAX_NEW_TOKENS,
    MIN_READABLE_CHARACTER_RATIO,
    NO_REPEAT_NGRAM_SIZE,
    REPETITION_PENALTY,
    SAFE_FALLBACK_MESSAGE,
    TEMPERATURE,
    TOP_K,
)
from learning.correction_resolver import CorrectionResolver
from personality.profile import Personality


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Discourage tokens that already appeared, applied before softmax."""

    if penalty == 1.0:
        return logits

    for token_id in set(generated_ids[0].tolist()):
        score = logits[0, token_id]

        if score > 0:
            logits[0, token_id] = score / penalty
        else:
            logits[0, token_id] = score * penalty

    return logits


def _blocked_ngram_tokens(
    generated_ids: list[int],
    ngram_size: int,
) -> set[int]:
    """Return next-tokens that would recreate an n-gram already generated."""

    if ngram_size <= 0 or len(generated_ids) < ngram_size:
        return set()

    prefix = tuple(generated_ids[-(ngram_size - 1):])
    blocked: set[int] = set()

    for start in range(len(generated_ids) - ngram_size + 1):
        window = tuple(generated_ids[start : start + ngram_size])

        if window[:-1] == prefix:
            blocked.add(window[-1])

    return blocked


class ChatEngine:
    def __init__(
        self,
        model: Kora,
        tokenizer: Tokenizer,
        memory_manager: Any,
        learning_engine: Any,
        personality: Personality | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.memory = memory_manager
        self.learning = learning_engine
        self.personality = personality or Personality()
        self.correction_resolver = CorrectionResolver()

        self.history: list[tuple[str, str]] = []

    def _find_direct_correction(self, user_message: str) -> str | None:
        """Backward-compatible correction lookup for standalone ``respond`` callers."""

        corrections = self.learning.list_corrections(limit=500)
        match = self.correction_resolver.resolve(user_message, corrections)
        return match.response if match.matched else None

    def _memory_context(self, user_message: str) -> str:
        memories = self.memory.recall(query=user_message, limit=5)

        if not memories:
            return ""

        lines = [f"- {item['content']}" for item in memories]
        return "Relevant memories:\n" + "\n".join(lines)

    def _build_prompt(self, user_message: str) -> str:
        sections: list[str] = []

        memory_context = self._memory_context(user_message)

        if memory_context:
            sections.append(memory_context)

        for user_text, kora_text in self.history[-3:]:
            sections.append(f"Ella: {user_text}\nKora: {kora_text}")

        sections.append(f"Ella: {user_message}\nKora:")

        return "\n\n".join(sections)

    def _generate(self, prompt: str) -> str:
        token_ids = self.tokenizer.encode(prompt).ids

        if not token_ids:
            return ""

        generated = torch.tensor([token_ids], dtype=torch.long)
        prompt_length = generated.shape[1]

        self.model.eval()

        eos_token_id = self.tokenizer.token_to_id("[EOS]")

        # The model's own context window, not the configured one. After a
        # retrain those routinely differ, and slicing to a longer window
        # than the model has raises inside forward().
        window = getattr(self.model, "context_length", CONTEXT_LENGTH)

        with torch.no_grad():
            for _ in range(MAX_NEW_TOKENS):
                model_input = generated[:, -window:]
                logits = self.model(model_input)
                next_logits = logits[:, -1, :].clone()

                next_logits = _apply_repetition_penalty(
                    next_logits, generated, REPETITION_PENALTY
                )

                blocked = _blocked_ngram_tokens(
                    generated[0].tolist(), NO_REPEAT_NGRAM_SIZE
                )

                for token_id in blocked:
                    next_logits[0, token_id] = float("-inf")

                next_logits = next_logits / max(TEMPERATURE, 0.01)

                if TOP_K > 0 and TOP_K < next_logits.shape[-1]:
                    values, _ = torch.topk(next_logits, TOP_K)
                    cutoff = values[:, -1].unsqueeze(-1)
                    next_logits = torch.where(
                        next_logits < cutoff,
                        torch.full_like(next_logits, float("-inf")),
                        next_logits,
                    )

                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

                generated = torch.cat([generated, next_token], dim=1)

                if eos_token_id is not None and next_token.item() == eos_token_id:
                    break

                decoded_so_far = self.tokenizer.decode(
                    generated[0, prompt_length:].tolist()
                )

                if any(
                    stop in decoded_so_far for stop in GENERATION_STOP_SEQUENCES
                ):
                    break

        response_ids = generated[0, prompt_length:].tolist()
        response = self.tokenizer.decode(response_ids)

        for stop_marker in GENERATION_STOP_SEQUENCES:
            response = response.split(stop_marker, maxsplit=1)[0]

        return response.strip()

    @staticmethod
    def _looks_usable(response: str) -> bool:
        if len(response) < 3:
            return False

        alphabetic = sum(character.isalpha() for character in response)

        if alphabetic < 3:
            return False

        printable = sum(
            character.isprintable() or character.isspace() for character in response
        )

        if printable / len(response) < MIN_READABLE_CHARACTER_RATIO:
            return False

        if re.search(r"(.)\1{" + str(MAX_IDENTICAL_TOKEN_RUN) + r",}", response):
            return False

        words = response.split()

        if len(words) >= 4:
            unique_ratio = len(set(words)) / len(words)

            if unique_ratio < 0.35:
                return False

        return True

    def generate_raw(self, user_message: str) -> str:
        """Generate a model response with no correction lookup or history write.

        Intended for ``ChatRouter``, which has already handled
        corrections/intents/memory/knowledge before reaching this
        fallback stage.
        """

        prompt = self._build_prompt(user_message)
        response = self._generate(prompt)

        if not self._looks_usable(response):
            return SAFE_FALLBACK_MESSAGE

        return response

    def respond(self, user_message: str) -> str:
        """Standalone chat entry point (correction lookup + model fallback).

        Kept for backward compatibility with callers that do not go
        through ``ChatRouter``. New code should prefer routing through
        ``brain.chat_router.ChatRouter`` so deterministic stages run
        first.
        """

        direct_correction = self._find_direct_correction(user_message)

        if direct_correction:
            response = direct_correction
        else:
            response = self.generate_raw(user_message)

        self.history.append((user_message, response))

        return response
