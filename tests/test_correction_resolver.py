"""Unit tests for learning.correction_resolver.CorrectionResolver."""

from __future__ import annotations

from learning.correction_resolver import CorrectionResolver, MatchType, normalize_text


def _correction(
    situation: str,
    response: str,
    created_at: str = "2024-01-01T00:00:00",
) -> dict:
    return {
        "situation": situation,
        "incorrect_response": "wrong",
        "corrected_response": response,
        "lesson": "lesson",
        "created_at": created_at,
    }


def test_normalize_text_strips_punctuation_and_case() -> None:
    assert normalize_text("Hello, Ella!") == "hello ella"
    assert normalize_text("  hello   world  ") == "hello world"


def test_exact_match() -> None:
    resolver = CorrectionResolver()
    corrections = [_correction("hello", "Hi Ella. How are you today?")]

    result = resolver.resolve("hello", corrections)

    assert result.matched is True
    assert result.response == "Hi Ella. How are you today?"
    assert result.match_type == MatchType.EXACT


def test_capitalization_difference_matches() -> None:
    resolver = CorrectionResolver()
    corrections = [_correction("hello", "Hi Ella.")]

    result = resolver.resolve("HELLO", corrections)

    assert result.matched is True
    assert result.match_type == MatchType.NORMALIZED_EXACT


def test_punctuation_difference_matches() -> None:
    resolver = CorrectionResolver()
    corrections = [_correction("hello", "Hi Ella.")]

    result = resolver.resolve("hello!!!", corrections)

    assert result.matched is True
    assert result.match_type == MatchType.NORMALIZED_EXACT


def test_extra_whitespace_matches() -> None:
    resolver = CorrectionResolver()
    corrections = [_correction("hello", "Hi Ella.")]

    result = resolver.resolve("   hello   ", corrections)

    assert result.matched is True


def test_fuzzy_match_close_wording() -> None:
    resolver = CorrectionResolver()
    corrections = [_correction("what is your name", "I am Kora.")]

    result = resolver.resolve("what is your names", corrections)

    assert result.matched is True
    assert result.match_type == MatchType.FUZZY


def test_unrelated_input_does_not_match() -> None:
    resolver = CorrectionResolver()
    corrections = [_correction("hello", "Hi Ella.")]

    result = resolver.resolve(
        "tell me about the weather forecast for tomorrow", corrections
    )

    assert result.matched is False
    assert result.match_type == MatchType.NONE


def test_most_specific_correction_wins() -> None:
    resolver = CorrectionResolver()
    corrections = [
        _correction("hello", "Generic hi."),
        _correction("hello there friend", "Specific greeting."),
    ]

    # Both normalize-match only their own exact text; simulate a tie by
    # matching the more specific one exactly.
    result = resolver.resolve("hello there friend", corrections)

    assert result.matched is True
    assert result.response == "Specific greeting."


def test_newest_correction_wins_on_tie() -> None:
    resolver = CorrectionResolver()
    corrections = [
        _correction("hello", "Older response.", created_at="2024-01-01T00:00:00"),
        _correction("hello", "Newer response.", created_at="2024-06-01T00:00:00"),
    ]

    result = resolver.resolve("hello", corrections)

    assert result.matched is True
    assert result.response == "Newer response."


def test_no_corrections_returns_unmatched() -> None:
    resolver = CorrectionResolver()

    result = resolver.resolve("hello", [])

    assert result.matched is False
    assert result.match_type == MatchType.NONE
