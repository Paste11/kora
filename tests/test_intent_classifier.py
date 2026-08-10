"""Unit tests for brain.intent_classifier.classify_intent."""

from __future__ import annotations

from brain.intent_classifier import Intent, classify_intent


def test_hello_routes_to_greeting() -> None:
    assert classify_intent("hello").intent == Intent.GREETING
    assert classify_intent("hi").intent == Intent.GREETING
    assert classify_intent("hey there").intent == Intent.GREETING


def test_good_morning_routes_correctly() -> None:
    assert classify_intent("good morning").intent == Intent.GOOD_MORNING
    assert classify_intent("Good Morning!").intent == Intent.GOOD_MORNING


def test_who_are_you_routes_to_identity() -> None:
    assert classify_intent("who are you").intent == Intent.IDENTITY
    assert classify_intent("what are you").intent == Intent.IDENTITY


def test_memory_query_routes_correctly() -> None:
    assert (
        classify_intent("what do you remember about me").intent
        == Intent.MEMORY_QUERY
    )
    assert (
        classify_intent("what do you know about me").intent == Intent.MEMORY_QUERY
    )


def test_thanks_and_farewell_route_correctly() -> None:
    assert classify_intent("thanks").intent == Intent.THANKS
    assert classify_intent("thank you").intent == Intent.THANKS
    assert classify_intent("bye").intent == Intent.FAREWELL
    assert classify_intent("goodbye").intent == Intent.FAREWELL


def test_general_chat_is_not_overclassified() -> None:
    result = classify_intent("tell me a story about a dragon")

    assert result.intent == Intent.GENERAL_CHAT
    assert result.confidence == 0.0


def test_empty_input_is_general_chat() -> None:
    result = classify_intent("   ")

    assert result.intent == Intent.GENERAL_CHAT


def test_result_includes_normalized_text() -> None:
    result = classify_intent("Hello!!!")

    assert result.normalized_text == "hello"
    assert result.matched_pattern is not None
