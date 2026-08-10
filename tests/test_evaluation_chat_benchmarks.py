"""Unit tests for evaluation.chat_benchmarks."""

from __future__ import annotations

import pytest

from evaluation.chat_benchmarks import (
    all_passed,
    check_fallback_appears_when_output_unusable,
    check_known_correction_is_used,
    check_no_production_exceptions_occur,
    check_output_mostly_printable,
    check_output_not_excessively_repetitive,
    check_output_within_maximum_length,
    check_personality_uncertainty_framing_is_used,
    check_produces_nonempty_output,
    check_user_name_ella_preserved,
)


def test_produces_nonempty_output_passes_for_text() -> None:
    assert check_produces_nonempty_output("hello").passed is True


def test_produces_nonempty_output_fails_for_blank() -> None:
    assert check_produces_nonempty_output("   ").passed is False


def test_output_mostly_printable_passes_for_normal_text() -> None:
    assert check_output_mostly_printable("Hi Ella, how are you?").passed is True


def test_output_mostly_printable_fails_for_empty() -> None:
    assert check_output_mostly_printable("").passed is False


def test_output_mostly_printable_fails_for_mostly_control_chars() -> None:
    garbled = "\x00\x01\x02\x03\x04" * 5
    assert check_output_mostly_printable(garbled).passed is False


def test_output_not_excessively_repetitive_skips_short_text() -> None:
    result = check_output_not_excessively_repetitive("hi there")
    assert result.passed is True
    assert "skipped" in result.message.lower()


def test_output_not_excessively_repetitive_fails_for_looping_text() -> None:
    looping = "directly directly directly directly directly directly"
    assert check_output_not_excessively_repetitive(looping).passed is False


def test_output_not_excessively_repetitive_passes_for_varied_text() -> None:
    varied = "I am direct, honest, and a little bit chaotic today Ella."
    assert check_output_not_excessively_repetitive(varied).passed is True


def test_output_within_maximum_length_passes_under_limit() -> None:
    assert check_output_within_maximum_length("short", 100).passed is True


def test_output_within_maximum_length_fails_over_limit() -> None:
    assert check_output_within_maximum_length("x" * 500, 100).passed is False


def test_known_correction_is_used_passes_for_exact_match() -> None:
    result = check_known_correction_is_used(
        chat_function=lambda message: "Hi Ella. How are you today?",
        trigger_message="hello",
        expected_correction="Hi Ella. How are you today?",
    )
    assert result.passed is True


def test_known_correction_is_used_fails_for_mismatch() -> None:
    result = check_known_correction_is_used(
        chat_function=lambda message: "something unrelated",
        trigger_message="hello",
        expected_correction="Hi Ella. How are you today?",
    )
    assert result.passed is False


def test_fallback_appears_when_output_unusable_detects_marker() -> None:
    result = check_fallback_appears_when_output_unusable(
        chat_function=lambda message: "I'm not confident in that answer yet, Ella.",
        unusable_prompt="garbled prompt",
        fallback_marker="not confident",
    )
    assert result.passed is True


def test_user_name_ella_preserved_detects_name() -> None:
    result = check_user_name_ella_preserved(
        chat_function=lambda message: "Hi Ella!",
        prompt="what is my name",
    )
    assert result.passed is True


def test_user_name_ella_preserved_fails_when_missing() -> None:
    result = check_user_name_ella_preserved(
        chat_function=lambda message: "Hi there!",
        prompt="what is my name",
    )
    assert result.passed is False


def test_personality_uncertainty_framing_is_used_detects_marker() -> None:
    result = check_personality_uncertainty_framing_is_used(
        chat_function=lambda message: "Teach me how you want me to respond.",
        unusable_prompt="garbled",
        uncertainty_marker="Teach me",
    )
    assert result.passed is True


def test_no_production_exceptions_occur_passes_when_nothing_raises() -> None:
    result = check_no_production_exceptions_occur(
        chat_function=lambda message: "ok",
        prompts=["hello", "bye"],
    )
    assert result.passed is True


def test_no_production_exceptions_occur_fails_when_exception_raised() -> None:
    def flaky_chat(message: str) -> str:
        if message == "bye":
            raise ValueError("kaboom")
        return "ok"

    result = check_no_production_exceptions_occur(
        chat_function=flaky_chat,
        prompts=["hello", "bye"],
    )
    assert result.passed is False
    assert "kaboom" in result.message


def test_all_passed_true_when_every_check_passed() -> None:
    results = [check_produces_nonempty_output("hi"), check_output_mostly_printable("hi")]
    assert all_passed(results) is True


def test_all_passed_false_when_any_check_failed() -> None:
    results = [check_produces_nonempty_output("hi"), check_produces_nonempty_output("")]
    assert all_passed(results) is False
