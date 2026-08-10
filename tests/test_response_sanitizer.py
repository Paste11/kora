"""Unit tests for brain.response_sanitizer.sanitize_response."""

from __future__ import annotations

from brain.response_sanitizer import sanitize_response


def test_collapses_repeated_whitespace() -> None:
    assert sanitize_response("hello   there\n\nfriend") == "hello there friend"


def test_limits_repeated_words() -> None:
    result = sanitize_response(
        "I am direct, directly, directly, and honestly."
    )

    assert "directly, directly" not in result


def test_removes_duplicate_adjacent_sentences() -> None:
    result = sanitize_response("I like cats. I like cats. I like dogs.")

    assert result.count("I like cats.") == 1
    assert "I like dogs." in result


def test_removes_incomplete_trailing_fragment() -> None:
    result = sanitize_response("This is a complete sentence. and then it just tra")

    assert result == "This is a complete sentence."


def test_preserves_valid_text_unchanged() -> None:
    text = "I am Kora. I remember what you teach me."
    assert sanitize_response(text) == text


def test_caps_output_length() -> None:
    long_text = "word " * 500
    result = sanitize_response(long_text, max_length=50)

    assert len(result) <= 50
