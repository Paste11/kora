"""Making a small model's tool calls survive contact with the registry.

The note at the top of ``ollama_brain`` is right about the problem and
wrong about the only fix. It says 7B-class models are the floor for
reliable tool calling, so a 7B is the default. On this machine that
model is 4.7 GB against 3.8 GB free - it does not fit, and Ella's laptop
stops responding whenever it loads.

But look at *how* small models fail. They rarely misunderstand the task;
they mis-*spell* it. ``read_files`` for ``read_file``. ``{"filepath":
...}`` for ``{"path": ...}``. ``"25"`` where an integer belongs. Those
are not reasoning failures that need a bigger model - they are format
failures, and format is something you can enforce from the outside.

Three enforcement layers, cheapest first:

1. **Name resolution.** A capability name is drawn from a set of ~21
   known strings. A near-miss is recoverable without asking the model
   anything; an unrecognizable one gets an error that *lists the real
   names* instead of a bare "no such capability".
2. **Argument discipline.** Each capability publishes an
   ``input_schema``. Unknown keys are dropped, obvious type slips are
   coerced, and missing required fields are reported precisely enough
   for the model to fix them on the next turn.
3. **Loop detection.** A small model that fails a call will often try
   the identical call again, and again, until the iteration cap burns
   out and Ella gets nothing. Repeating an already-failed call is
   treated as a dead end rather than a fresh attempt.

What none of these layers may do is make a call *more* permitted than it
was. Coercion only ever narrows arguments - dropping unknown keys,
tightening types - and the gate still sees the final dictionary and
still classifies it. There is deliberately no path here that edits an
argument the gate would escalate on. See ``test_kora_os_tool_discipline``
for the tests that hold that line.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any

#: How close a misspelling must be before it is silently corrected.
#: 0.82 accepts read_files -> read_file and list_process -> list_processes
#: while rejecting genuinely different words, which must come back as an
#: error the model can read rather than a guess it cannot see.
NAME_MATCH_THRESHOLD = 0.82


@dataclass
class ArgumentReport:
    """The result of holding one argument dict against its schema."""

    arguments: dict[str, Any]
    dropped: list[str] = field(default_factory=list)
    coerced: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    wrong_type: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether the call can proceed. Dropped/coerced keys are fine."""

        return not self.missing and not self.wrong_type

    @property
    def changed(self) -> bool:
        return bool(self.dropped or self.coerced)

    def problem_text(self) -> str:
        """What to tell the model so its next attempt is different."""

        parts: list[str] = []

        if self.missing:
            parts.append(f"missing required argument(s): {', '.join(self.missing)}")

        if self.wrong_type:
            parts.append(f"wrong type for: {', '.join(self.wrong_type)}")

        return "; ".join(parts)


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_capability_name(
    name: str,
    valid_names: list[str],
) -> tuple[str | None, str | None]:
    """Map a model-supplied tool name onto a real capability.

    Returns ``(resolved, note)``. ``resolved`` is ``None`` when nothing
    close enough exists, in which case ``note`` is an error naming the
    real options. When a correction was applied, ``note`` describes it so
    the caller can record that a repair happened.
    """

    if not name:
        return None, f"No tool name given. Valid tools: {', '.join(sorted(valid_names))}"

    if name in valid_names:
        return name, None

    # Case and punctuation slips: readFile, Read_File, read-file.
    normalized = _normalize(name)
    by_normal = {_normalize(candidate): candidate for candidate in valid_names}

    if normalized in by_normal:
        resolved = by_normal[normalized]
        return resolved, f"corrected tool name '{name}' to '{resolved}'"

    # Near misses: singular/plural, a dropped letter.
    close = difflib.get_close_matches(
        normalized, list(by_normal), n=1, cutoff=NAME_MATCH_THRESHOLD
    )

    if close:
        resolved = by_normal[close[0]]
        return resolved, f"corrected tool name '{name}' to '{resolved}'"

    return None, (
        f"There is no tool called '{name}'. The tools that exist are: "
        f"{', '.join(sorted(valid_names))}. Use one of those exactly."
    )


def _coerce_scalar(value: Any, expected: str) -> tuple[Any, bool]:
    """Coerce a value to ``expected``. Returns ``(value, succeeded)``."""

    if expected == "string":
        if isinstance(value, str):
            return value, True
        if isinstance(value, (int, float, bool)):
            return str(value), True
        return value, False

    if expected in {"integer", "number"}:
        if isinstance(value, bool):  # bool is an int subclass; not a number here
            return value, False
        if isinstance(value, int) and expected == "integer":
            return value, True
        if isinstance(value, (int, float)):
            return (int(value) if expected == "integer" else float(value)), True
        if isinstance(value, str):
            text = value.strip()
            try:
                return (int(text) if expected == "integer" else float(text)), True
            except ValueError:
                return value, False
        return value, False

    if expected == "boolean":
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "1"}:
                return True, True
            if lowered in {"false", "no", "0"}:
                return False, True
        return value, False

    if expected == "array":
        if isinstance(value, list):
            return value, True
        # A single value where a list belongs is a common small-model slip.
        if isinstance(value, (str, int, float)):
            return [value], True
        return value, False

    if expected == "object":
        if isinstance(value, dict):
            return value, True
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return value, False
            if isinstance(parsed, dict):
                return parsed, True
        return value, False

    # Unknown/absent type declaration: accept as-is.
    return value, True


def discipline_arguments(
    arguments: dict[str, Any] | None,
    input_schema: dict[str, Any],
) -> ArgumentReport:
    """Hold ``arguments`` against ``input_schema``, narrowing only."""

    supplied = dict(arguments or {})
    properties: dict[str, Any] = input_schema.get("properties", {}) or {}
    required: list[str] = list(input_schema.get("required", []) or [])

    report = ArgumentReport(arguments={})

    for key, value in supplied.items():
        if key not in properties:
            # Handlers are called with **arguments, so an unknown key is
            # a guaranteed TypeError. Dropping it turns a hard failure
            # into a call that might still be exactly right.
            report.dropped.append(key)
            continue

        spec = properties[key] or {}
        expected = spec.get("type")

        if value is None:
            report.dropped.append(key)
            continue

        if expected:
            coerced, succeeded = _coerce_scalar(value, expected)

            if not succeeded:
                report.wrong_type.append(f"{key} (expected {expected})")
                continue

            if type(coerced) is not type(value):
                report.coerced.append(key)

            value = coerced

        enum = spec.get("enum")

        if enum and value not in enum:
            report.wrong_type.append(f"{key} (must be one of {', '.join(map(str, enum))})")
            continue

        report.arguments[key] = value

    for key in required:
        if key not in report.arguments:
            report.missing.append(key)

    return report


def describe_capability(capability: Any) -> str:
    """A compact signature the model can act on in one line."""

    schema = getattr(capability, "input_schema", {}) or {}
    properties: dict[str, Any] = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])

    if not properties:
        return f"{capability.name}() - takes no arguments"

    parts = [
        f"{key}: {(spec or {}).get('type', 'any')}"
        + ("" if key in required else " (optional)")
        for key, spec in properties.items()
    ]

    return f"{capability.name}({', '.join(parts)})"


def constrained_schema(input_schema: dict[str, Any]) -> dict[str, Any]:
    """The schema handed to Ollama's ``format`` for a constrained retry.

    Ollama compiles this into a sampling grammar, so a retry physically
    cannot emit a key that is not declared or a value of the wrong type.
    ``required`` is set to every declared property because a constrained
    generation that omits an optional field is indistinguishable from one
    that failed - and for a *repair* attempt we would rather the model
    commit to a value than leave it out again.
    """

    properties = input_schema.get("properties", {}) or {}

    return {
        "type": "object",
        "properties": properties,
        "required": list(input_schema.get("required", []) or []),
    }


class CallLedger:
    """Remembers what has already been tried, so loops end.

    A small model that gets an error will frequently re-issue the byte-
    identical call. Without this the iteration cap is spent repeating one
    mistake and Ella gets no answer at all.
    """

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}

    @staticmethod
    def _key(name: str, arguments: dict[str, Any]) -> str:
        try:
            rendered = json.dumps(arguments, sort_keys=True, default=str)
        except (TypeError, ValueError):
            rendered = str(arguments)

        return f"{name}:{rendered}"

    def record(self, name: str, arguments: dict[str, Any]) -> int:
        """Record an attempt and return how many times it has been made."""

        key = self._key(name, arguments)
        self._seen[key] = self._seen.get(key, 0) + 1

        return self._seen[key]

    def is_repeat(self, name: str, arguments: dict[str, Any]) -> bool:
        return self._key(name, arguments) in self._seen
