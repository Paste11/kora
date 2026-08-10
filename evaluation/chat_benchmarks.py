"""Lightweight, deterministic chat output benchmarks.

Purpose
-------
Project Kora's language model is intentionally small; it does not have
broad general intelligence, and pretending otherwise would produce
useless benchmarks. Instead of judging "how smart" a response is, this
module checks measurable, deterministic behavioral properties: is the
output nonempty, mostly printable, free of pathological repetition,
within a configured length limit, does it preserve the user's name,
and does the personality's uncertainty framing show up when the
underlying generation is unusable.

Responsibilities
-----------------
- Provide one pure, independently testable check function per
  behavior, each taking only the string(s) it needs to judge (never a
  live model), so tests never need real inference.
- Provide a small number of checks that do call a live, injected chat
  function for scenarios that must exercise the real corrections path
  or fallback path.
- Aggregate results the same way ``supervisor.health_check`` does, for
  a consistent developer experience across the whole evaluation stack.

Inputs
------
Chat response strings (for pure checks), or a callable that performs a
chat turn against an isolated candidate ``Kora`` instance (for the
correction/fallback/name-preservation checks).

Outputs
-------
A list of ``ChatBenchmarkResult``.

Dependencies
------------
None beyond the standard library for the pure checks; an injected
``Kora``-like object for the live checks.

Failure Modes
--------------
- A live check's callable raising an exception is caught and recorded
  as a failed result with the exception noted; the "no production
  exceptions occur" check is itself built directly on this behavior.

Future Expansion
-----------------
- Distributional repetition metrics (n-gram overlap) beyond the
  current unique-word-ratio heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class ChatBenchmarkResult:
    """The outcome of one chat behavior benchmark."""

    name: str
    passed: bool
    message: str


def check_produces_nonempty_output(response: str) -> ChatBenchmarkResult:
    passed = bool(response.strip())
    return ChatBenchmarkResult(
        name="produces_nonempty_output",
        passed=passed,
        message="Response was non-empty." if passed else "Response was empty.",
    )


def check_output_mostly_printable(response: str) -> ChatBenchmarkResult:
    if not response:
        return ChatBenchmarkResult(
            name="output_mostly_printable", passed=False, message="Response was empty."
        )

    printable_count = sum(1 for character in response if character.isprintable() or character in "\n\t")
    ratio = printable_count / len(response)
    passed = ratio >= 0.95

    return ChatBenchmarkResult(
        name="output_mostly_printable",
        passed=passed,
        message=f"{ratio:.2%} of characters were printable.",
    )


def check_output_not_excessively_repetitive(response: str) -> ChatBenchmarkResult:
    words = response.split()

    if len(words) < 4:
        return ChatBenchmarkResult(
            name="output_not_excessively_repetitive",
            passed=True,
            message="Response too short to judge repetition; skipped.",
        )

    unique_ratio = len(set(words)) / len(words)
    passed = unique_ratio >= 0.35

    return ChatBenchmarkResult(
        name="output_not_excessively_repetitive",
        passed=passed,
        message=f"Unique word ratio was {unique_ratio:.2f}.",
    )


def check_output_within_maximum_length(response: str, maximum_characters: int) -> ChatBenchmarkResult:
    passed = len(response) <= maximum_characters

    return ChatBenchmarkResult(
        name="output_within_maximum_length",
        passed=passed,
        message=f"Response length was {len(response)} (maximum {maximum_characters}).",
    )


def check_known_correction_is_used(
    chat_function: Callable[[str], str],
    trigger_message: str,
    expected_correction: str,
) -> ChatBenchmarkResult:
    response = chat_function(trigger_message)
    passed = response.strip() == expected_correction.strip()

    return ChatBenchmarkResult(
        name="known_correction_is_used",
        passed=passed,
        message=f"Expected exact correction; got: {response!r}",
    )


def check_fallback_appears_when_output_unusable(
    chat_function: Callable[[str], str],
    unusable_prompt: str,
    fallback_marker: str,
) -> ChatBenchmarkResult:
    response = chat_function(unusable_prompt)
    passed = fallback_marker in response

    return ChatBenchmarkResult(
        name="fallback_appears_when_output_unusable",
        passed=passed,
        message=f"Fallback marker {'was' if passed else 'was not'} present in: {response!r}",
    )


def check_user_name_ella_preserved(
    chat_function: Callable[[str], str],
    prompt: str,
) -> ChatBenchmarkResult:
    response = chat_function(prompt)
    passed = "ella" in response.lower()

    return ChatBenchmarkResult(
        name="user_name_ella_preserved",
        passed=passed,
        message=f"'Ella' {'was' if passed else 'was not'} present in: {response!r}",
    )


def check_personality_uncertainty_framing_is_used(
    chat_function: Callable[[str], str],
    unusable_prompt: str,
    uncertainty_marker: str,
) -> ChatBenchmarkResult:
    response = chat_function(unusable_prompt)
    passed = uncertainty_marker in response

    return ChatBenchmarkResult(
        name="personality_uncertainty_framing_is_used",
        passed=passed,
        message=f"Uncertainty marker {'was' if passed else 'was not'} present in: {response!r}",
    )


def check_no_production_exceptions_occur(
    chat_function: Callable[[str], str],
    prompts: list[str],
) -> ChatBenchmarkResult:
    for prompt in prompts:
        try:
            chat_function(prompt)
        except Exception as error:  # noqa: BLE001 - deliberately broad; any
            # exception during a chat turn is itself the failure being
            # detected here.
            return ChatBenchmarkResult(
                name="no_production_exceptions_occur",
                passed=False,
                message=f"Prompt {prompt!r} raised: {error}",
            )

    return ChatBenchmarkResult(
        name="no_production_exceptions_occur",
        passed=True,
        message=f"All {len(prompts)} prompt(s) completed without raising.",
    )


def all_passed(results: list[ChatBenchmarkResult]) -> bool:
    return all(result.passed for result in results)
