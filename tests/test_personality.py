"""Unit tests for personality.profile.Personality."""

from __future__ import annotations

from personality.profile import Personality, PersonalityProfile


def test_default_profile_has_expected_bounds() -> None:
    profile = PersonalityProfile()

    for value in (profile.humor, profile.directness, profile.chaos, profile.warmth):
        assert 0.0 <= value <= 1.0


def test_greeting_addresses_the_user_by_name() -> None:
    personality = Personality(user_name="Ella")

    assert "Ella" in personality.greeting()


def test_sign_off_addresses_the_user_by_name() -> None:
    personality = Personality(user_name="Ella")

    assert "Ella" in personality.sign_off()


def test_frame_uncertainty_without_topic() -> None:
    personality = Personality(user_name="Ella")

    message = personality.frame_uncertainty()

    assert "Ella" in message
    assert "don't know enough" in message


def test_frame_uncertainty_with_topic_mentions_it() -> None:
    personality = Personality(user_name="Ella")

    message = personality.frame_uncertainty(topic="quantum computing")

    assert "quantum computing" in message


def test_acknowledge_mistake_includes_the_mistake_description() -> None:
    personality = Personality(user_name="Ella")

    message = personality.acknowledge_mistake("gave the wrong file path")

    assert "gave the wrong file path" in message
    assert "Ella" in message


def test_celebrate_includes_the_achievement() -> None:
    personality = Personality(user_name="Ella")

    message = personality.celebrate("all tests passing")

    assert "all tests passing" in message


def test_warn_about_risk_includes_action_and_risk_level() -> None:
    personality = Personality(user_name="Ella")

    message = personality.warn_about_risk(action="delete old logs", risk="high")

    assert "delete old logs" in message
    assert "high-risk" in message


def test_report_rollback_includes_label_and_reason() -> None:
    personality = Personality(user_name="Ella")

    message = personality.report_rollback(
        label="memory-index-upgrade", reason="benchmarks regressed"
    )

    assert "memory-index-upgrade" in message
    assert "benchmarks regressed" in message


def test_custom_user_name_is_respected() -> None:
    personality = Personality(user_name="Skipper")

    assert "Skipper" in personality.greeting()
