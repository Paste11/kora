"""Unit tests for learning.engine.LearningEngine."""

from __future__ import annotations

import pytest

from learning.engine import LearningEngine


def test_learn_correction_persists_record(
    learning_engine: LearningEngine,
) -> None:
    record = learning_engine.learn_correction(
        situation="Ella asks what her name is.",
        incorrect_response="I do not know.",
        corrected_response="Your name is Ella.",
        lesson="Always remember Ella's name.",
    )

    assert record["situation"] == "Ella asks what her name is."
    assert record["corrected_response"] == "Your name is Ella."
    assert record["lesson"] == "Always remember Ella's name."
    assert "created_at" in record


def test_learn_correction_logs_audit_entry(
    learning_engine: LearningEngine,
) -> None:
    learning_engine.learn_correction(
        situation="Situation",
        incorrect_response="Wrong",
        corrected_response="Right",
        lesson="Lesson",
    )

    recent_audit = learning_engine.audit.read_recent(limit=1)
    assert recent_audit[0]["action"] == "learn_correction"


@pytest.mark.parametrize(
    "field",
    ["situation", "corrected_response"],
)
def test_learn_correction_rejects_empty_required_fields(
    learning_engine: LearningEngine,
    field: str,
) -> None:
    kwargs = {
        "situation": "Situation",
        "incorrect_response": "Wrong",
        "corrected_response": "Right",
        "lesson": "Lesson",
    }
    kwargs[field] = "   "

    with pytest.raises(ValueError):
        learning_engine.learn_correction(**kwargs)


def test_teach_style_correction_stores_no_invented_fields(
    learning_engine: LearningEngine,
) -> None:
    """A /teach record holds the trigger and the answer, nothing else."""

    record = learning_engine.learn_correction(
        situation="hello",
        corrected_response="Hi Ella. How are you today?",
    )

    assert record["incorrect_response"] == ""
    assert record["lesson"] == ""
    assert record["corrected_response"] == "Hi Ella. How are you today?"


def test_learn_correction_allows_empty_lesson(
    learning_engine: LearningEngine,
) -> None:
    record = learning_engine.learn_correction(
        situation="Situation",
        incorrect_response="Wrong",
        corrected_response="Right",
        lesson="",
    )

    assert record["lesson"] == ""


def test_list_corrections_returns_most_recent_first(
    learning_engine: LearningEngine,
) -> None:
    learning_engine.learn_correction(
        situation="First situation",
        incorrect_response="Wrong",
        corrected_response="Right",
        lesson="Lesson",
    )
    learning_engine.learn_correction(
        situation="Second situation",
        incorrect_response="Wrong",
        corrected_response="Right",
        lesson="Lesson",
    )

    corrections = learning_engine.list_corrections(limit=10)

    assert len(corrections) == 2
    assert corrections[0]["situation"] == "Second situation"
    assert corrections[1]["situation"] == "First situation"


def test_list_corrections_returns_empty_list_when_no_file(
    learning_engine: LearningEngine,
) -> None:
    assert learning_engine.list_corrections() == []


def test_correction_count_reflects_number_of_records(
    learning_engine: LearningEngine,
) -> None:
    assert learning_engine.correction_count() == 0

    learning_engine.learn_correction(
        situation="Situation",
        incorrect_response="Wrong",
        corrected_response="Right",
        lesson="Lesson",
    )

    assert learning_engine.correction_count() == 1


def test_list_corrections_skips_corrupted_lines(
    learning_engine: LearningEngine,
) -> None:
    learning_engine.learn_correction(
        situation="Good situation",
        incorrect_response="Wrong",
        corrected_response="Right",
        lesson="Lesson",
    )

    with learning_engine.corrections_file.open("a", encoding="utf-8") as file:
        file.write("not valid json\n")

    corrections = learning_engine.list_corrections()

    assert len(corrections) == 1
    assert corrections[0]["situation"] == "Good situation"
