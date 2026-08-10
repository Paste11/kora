"""Kora's personality: the consistent voice layer above raw model output.

Purpose
-------
Project Kora's charter is explicit that Kora is upbeat, direct, honest,
funny, slightly chaotic, protective, curious, and supportive -
professional underneath the humor. Raw model generations and templated
system messages do not carry that voice by themselves. This module is
the single place that owns Kora's tone so it can be reused consistently
across chat, status reports, error messages, and future voice/desktop
front ends.

Responsibilities
-----------------
- Provide deterministic, testable phrasing for common situations
  (greeting, uncertainty, mistakes, success, risk warnings).
- Keep tone data (the phrase templates) separate from the logic that
  picks them, so new phrases can be added without touching call sites.

Inputs
------
A situation to phrase (e.g. "I do not know this yet") and optional
context (a topic, a mistake description, etc.).

Outputs
-------
Plain strings in Kora's voice, always addressing Ella by name.

Dependencies
------------
None outside the standard library. This module intentionally has zero
dependencies on the model, memory, or knowledge systems so it can be
reused anywhere in the codebase, including in front ends that do not
load the full ``Kora`` orchestrator.

Failure Modes
--------------
- None expected; all methods are pure string formatting over fixed
  templates and never raise under normal use.

Future Expansion
-----------------
- Configurable humor/chaos intensity per user preference.
- Localization / alternate personas.
- Voice-synthesis-friendly phrasing (shorter sentences, no markdown).
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import USER_NAME


@dataclass(frozen=True)
class PersonalityProfile:
    """Tunable knobs describing how strongly a trait shows up in speech.

    Each value is on a 0.0-1.0 scale. They are not yet used to drive
    randomized phrase selection (kept deterministic for testability),
    but they are exposed so future work can weight phrase choice by
    trait intensity without changing this class's public shape.
    """

    humor: float = 0.6
    directness: float = 0.9
    chaos: float = 0.3
    warmth: float = 0.8


class Personality:
    """Applies Kora's consistent voice to messages Kora produces."""

    def __init__(
        self,
        profile: PersonalityProfile | None = None,
        user_name: str = USER_NAME,
    ) -> None:
        self.profile = profile or PersonalityProfile()
        self.user_name = user_name

    def greeting(self) -> str:
        return f"Hey {self.user_name}, Kora's online and ready to go."

    def sign_off(self) -> str:
        return f"Logging off for now, {self.user_name}. Ping me anytime."

    def frame_uncertainty(self, topic: str | None = None) -> str:
        subject = f" about {topic}" if topic else ""

        return (
            f"I don't know enough{subject} to answer reliably yet, "
            f"{self.user_name}. Teach me the response you want me to "
            "learn and I'll remember it."
        )

    def acknowledge_mistake(self, mistake: str) -> str:
        return (
            f"You're right, that was a mistake: {mistake}. "
            f"Thanks for catching it, {self.user_name} - I've logged it "
            "so I don't repeat it."
        )

    def celebrate(self, achievement: str) -> str:
        return f"Nice, {achievement}! Chalking that up as a win, {self.user_name}."

    def warn_about_risk(self, action: str, risk: str) -> str:
        return (
            f"Heads up, {self.user_name}: '{action}' is a {risk}-risk "
            "action. I'll wait for your approval before touching anything."
        )

    def report_rollback(self, label: str, reason: str) -> str:
        return (
            f"That change ('{label}') didn't pass verification, so I "
            f"rolled it back automatically, {self.user_name}. "
            f"Reason: {reason}. Nothing was left broken."
        )
