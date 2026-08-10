"""API failures must name the actual fix, not blame the network.

The motivating bug: an account with no credit produced "could not reach
my reasoning engine, check the connection" while the connection was
perfect. That sends Ella to debug the wrong thing entirely.
"""

from __future__ import annotations

import pytest

from kora_os.brains.claude_brain import describe_api_error


def test_no_credit_points_at_billing_not_the_network():
    message = describe_api_error(
        Exception(
            "Error code: 400 - {'type': 'error', 'error': {'type': "
            "'invalid_request_error', 'message': 'Your credit balance is too low "
            "to access the Anthropic API. Please go to Plans & Billing to upgrade "
            "or purchase credits.'}}"
        )
    )

    assert "credit" in message.lower()
    assert "console.anthropic.com" in message
    assert "network" not in message.lower()
    assert "connection" not in message.lower()


def test_no_credit_explains_it_is_separate_from_a_subscription():
    """The most common misunderstanding this error causes."""

    message = describe_api_error(Exception("credit balance is too low"))

    assert "subscription" in message.lower()


def test_bad_key_points_at_the_key():
    message = describe_api_error(Exception("Error code: 401 - authentication_error"))

    assert "key" in message.lower()
    assert "credit" not in message.lower()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Error code: 429 rate_limit_error", "rate limited"),
        ("Error code: 529 overloaded_error", "overloaded"),
        ("Error code: 404 not_found_error", "model"),
    ],
)
def test_common_api_errors_are_named(raw, expected):
    assert expected in describe_api_error(Exception(raw)).lower()


def test_network_errors_still_mention_the_network():
    message = describe_api_error(Exception("Connection timeout to api.anthropic.com"))

    assert "network" in message.lower()


def test_unknown_errors_are_passed_through_not_swallowed():
    """An unrecognised failure must still show its real text."""

    message = describe_api_error(ValueError("something entirely unexpected"))

    assert "something entirely unexpected" in message
    assert "ValueError" in message
