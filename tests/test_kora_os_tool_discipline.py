"""Enforcing tool-call format from outside the model.

The claim these tests defend is that a small model's tool-calling
failures are format failures, not reasoning failures, and that format can
be enforced cheaply. If that holds, Kora does not need a 7B model that
does not fit in this laptop's RAM.

The most important test in this file is the last one. Every correction
here narrows a call - drops keys, tightens types - and none of them may
ever make a call more permitted than the model asked for. The permission
gate is the load-bearing safety property of Kora OS; a repair layer that
could launder an argument past it would be worse than no repair layer.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from kora_os.brains.ollama_brain import OllamaBrain
from kora_os.brains.tool_discipline import (
    CallLedger,
    constrained_schema,
    describe_capability,
    discipline_arguments,
    resolve_capability_name,
)
from kora_os.capabilities.registry import Capability, CapabilityRegistry
from kora_os.permissions.gate import PermissionGate, Tier, classify_arguments

VALID = [
    "read_file", "write_file", "list_directory", "search_files",
    "system_status", "list_processes", "fetch_url", "delete_path",
]


# --- Layer 1: the tool name ------------------------------------------


def test_exact_name_passes_through_untouched():
    resolved, note = resolve_capability_name("read_file", VALID)

    assert resolved == "read_file"
    assert note is None


@pytest.mark.parametrize(
    "supplied",
    ["readFile", "Read_File", "read-file", "READ_FILE", "readfile"],
)
def test_case_and_punctuation_slips_are_corrected(supplied):
    resolved, note = resolve_capability_name(supplied, VALID)

    assert resolved == "read_file"
    assert note and "corrected" in note


@pytest.mark.parametrize(
    "supplied,expected",
    [
        ("read_files", "read_file"),
        ("list_process", "list_processes"),
        ("system_stats", "system_status"),
        ("fetch_urls", "fetch_url"),
    ],
)
def test_near_misses_are_corrected(supplied, expected):
    """The single most common small-model failure: a plural."""

    resolved, _note = resolve_capability_name(supplied, VALID)

    assert resolved == expected


@pytest.mark.parametrize(
    "invented",
    ["send_email", "execute_shell", "browse_internet", "delete_everything"],
)
def test_invented_tools_are_refused_not_guessed(invented):
    """A wholly invented capability must never be mapped onto a real one.

    Guessing here is far worse than failing: 'delete_everything' nudged
    onto 'delete_path' would run a destructive call the model never
    actually asked for.
    """

    resolved, note = resolve_capability_name(invented, VALID)

    assert resolved is None
    assert note and invented in note


def test_refusal_lists_the_real_tools():
    """The error is the model's only view of the truth - it must be usable."""

    _resolved, note = resolve_capability_name("frobnicate", VALID)

    assert "read_file" in note
    assert "system_status" in note


def test_empty_name_is_refused():
    resolved, note = resolve_capability_name("", VALID)

    assert resolved is None
    assert note


# --- Layer 2: the arguments ------------------------------------------


SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "limit": {"type": "integer"},
        "recursive": {"type": "boolean"},
        "tags": {"type": "array"},
    },
    "required": ["path"],
}


def test_correct_arguments_are_left_alone():
    report = discipline_arguments({"path": "D:/notes.txt", "limit": 10}, SCHEMA)

    assert report.ok
    assert not report.changed
    assert report.arguments == {"path": "D:/notes.txt", "limit": 10}


def test_unknown_keys_are_dropped():
    """Handlers are called with **arguments, so an unknown key is fatal."""

    report = discipline_arguments(
        {"path": "D:/notes.txt", "filepath": "D:/notes.txt", "mode": "r"}, SCHEMA
    )

    assert report.ok
    assert set(report.dropped) == {"filepath", "mode"}
    assert report.arguments == {"path": "D:/notes.txt"}


@pytest.mark.parametrize(
    "supplied,expected",
    [("25", 25), (25.0, 25)],
)
def test_quoted_and_float_integers_are_coerced(supplied, expected):
    report = discipline_arguments({"path": "x", "limit": supplied}, SCHEMA)

    assert report.ok
    assert report.arguments["limit"] == expected
    assert "limit" in report.coerced


@pytest.mark.parametrize(
    "supplied,expected",
    [("true", True), ("false", False), ("yes", True), ("0", False)],
)
def test_string_booleans_are_coerced(supplied, expected):
    report = discipline_arguments({"path": "x", "recursive": supplied}, SCHEMA)

    assert report.ok
    assert report.arguments["recursive"] is expected


def test_a_bare_value_becomes_a_single_item_array():
    report = discipline_arguments({"path": "x", "tags": "notes"}, SCHEMA)

    assert report.ok
    assert report.arguments["tags"] == ["notes"]


def test_missing_required_argument_is_reported_by_name():
    report = discipline_arguments({"limit": 5}, SCHEMA)

    assert not report.ok
    assert report.missing == ["path"]
    assert "path" in report.problem_text()


def test_uncoercible_type_is_reported_not_silently_passed():
    report = discipline_arguments({"path": "x", "limit": "not a number"}, SCHEMA)

    assert not report.ok
    assert any("limit" in item for item in report.wrong_type)


def test_booleans_are_not_accepted_as_integers():
    """bool subclasses int in Python; a schema saying integer means integer."""

    report = discipline_arguments({"path": "x", "limit": True}, SCHEMA)

    assert not report.ok


def test_enum_violations_are_rejected():
    schema = {
        "type": "object",
        "properties": {"mode": {"type": "string", "enum": ["read", "write"]}},
        "required": ["mode"],
    }

    assert not discipline_arguments({"mode": "append"}, schema).ok
    assert discipline_arguments({"mode": "read"}, schema).ok


def test_none_values_are_dropped_rather_than_passed_through():
    report = discipline_arguments({"path": "x", "limit": None}, SCHEMA)

    assert report.ok
    assert "limit" not in report.arguments


def test_empty_arguments_against_an_empty_schema_is_fine():
    report = discipline_arguments({}, {"type": "object", "properties": {}})

    assert report.ok
    assert report.arguments == {}


# --- Layer 3: the constrained retry schema ---------------------------


def test_constrained_schema_keeps_properties_and_required():
    schema = constrained_schema(SCHEMA)

    assert schema["type"] == "object"
    assert set(schema["properties"]) == set(SCHEMA["properties"])
    assert schema["required"] == ["path"]


def test_capability_description_is_one_readable_line():
    capability = Capability(
        name="read_file",
        description="Read a file.",
        tier=Tier.AUTO,
        input_schema=SCHEMA,
        handler=lambda **_: None,
    )

    described = describe_capability(capability)

    assert described.startswith("read_file(")
    assert "path: string" in described
    assert "limit: integer (optional)" in described


def test_a_capability_with_no_arguments_says_so():
    capability = Capability(
        name="system_status",
        description="State.",
        tier=Tier.AUTO,
        input_schema={"type": "object", "properties": {}},
        handler=lambda: None,
    )

    assert "no arguments" in describe_capability(capability)


# --- Layer 4: loop detection -----------------------------------------


def test_an_identical_call_is_recognised_as_a_repeat():
    ledger = CallLedger()
    ledger.record("read_file", {"path": "D:/x.txt"})

    assert ledger.is_repeat("read_file", {"path": "D:/x.txt"})


def test_key_order_does_not_disguise_a_repeat():
    ledger = CallLedger()
    ledger.record("read_file", {"path": "x", "limit": 1})

    assert ledger.is_repeat("read_file", {"limit": 1, "path": "x"})


def test_a_genuinely_different_call_is_not_a_repeat():
    ledger = CallLedger()
    ledger.record("read_file", {"path": "D:/x.txt"})

    assert not ledger.is_repeat("read_file", {"path": "D:/y.txt"})
    assert not ledger.is_repeat("write_file", {"path": "D:/x.txt"})


def test_unserializable_arguments_do_not_crash_the_ledger():
    ledger = CallLedger()
    ledger.record("read_file", {"path": object()})

    assert ledger.record("read_file", {"path": "x"}) == 1


# --- The line that must not move -------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "C:/Users/example/.ssh/id_rsa",
        "C:/Users/example/AppData/Local/Google/Chrome/User Data/Default/Login Data",
        "D:/Project-Kora/.env",
    ],
)
def test_discipline_never_launders_an_argument_past_the_gate(path):
    """The whole repair layer must be invisible to the permission gate.

    Coercion only ever narrows. If disciplining arguments could change
    how the gate classifies them, a malformed tool call would become a
    way to reach a credential store - which is precisely the thing no
    autonomy level is allowed to unlock.
    """

    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    before, _ = classify_arguments({"path": path})
    report = discipline_arguments({"path": path, "bogus": "x"}, schema)
    after, _ = classify_arguments(report.arguments)

    assert report.ok
    assert after is before, "disciplining arguments changed the gate's verdict"
    assert after is not Tier.AUTO, "this fixture should be an escalating path"


def test_dropping_keys_can_only_reduce_what_the_gate_sees():
    """A dropped key cannot introduce an escalation, only remove one.

    Removing an argument the handler would have rejected anyway is safe:
    the call becomes strictly less capable, never more.
    """

    schema = {
        "type": "object",
        "properties": {"name_contains": {"type": "string"}},
        "required": [],
    }

    report = discipline_arguments(
        {"name_contains": "chrome", "path": "C:/Users/example/.ssh/id_rsa"}, schema
    )

    assert report.ok
    assert "path" in report.dropped

    tier, _ = classify_arguments(report.arguments)
    assert tier is Tier.AUTO


# --- End to end, against a model that misbehaves on purpose ----------


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeOllama:
    """Replays a scripted sequence of Ollama replies.

    Records every request so a test can assert what was actually asked -
    in particular whether the constrained retry carried a ``format``.
    """

    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def post(self, _url: str, json: dict | None = None, **_kwargs):
        self.requests.append(json or {})
        payload = self.replies.pop(0) if self.replies else {"message": {"content": "done"}}
        return _FakeResponse(payload)


def _registry() -> CapabilityRegistry:
    calls: list[dict] = []

    def read_file(path: str, limit: int = 10) -> str:
        calls.append({"path": path, "limit": limit})
        return f"contents of {path}"

    registry = CapabilityRegistry(PermissionGate(autonomy="trusted"))
    registry.register(
        Capability(
            name="read_file",
            description="Read a file.",
            tier=Tier.AUTO,
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
            handler=read_file,
        )
    )
    registry.invoked = calls  # type: ignore[attr-defined]

    return registry


def _tool_call(name: str, arguments: dict) -> dict:
    return {"message": {"content": "", "tool_calls": [
        {"function": {"name": name, "arguments": arguments}}
    ]}}


def _brain(registry: CapabilityRegistry, replies: list[dict]) -> tuple[OllamaBrain, _FakeOllama]:
    brain = OllamaBrain(registry)
    fake = _FakeOllama(replies)
    brain._client = lambda: fake  # type: ignore[method-assign]

    return brain, fake


def test_a_misspelled_tool_name_still_runs_the_right_capability():
    registry = _registry()
    brain, _fake = _brain(
        registry,
        [
            _tool_call("read_files", {"path": "D:/notes.txt"}),
            {"message": {"content": "Here is the file."}},
        ],
    )

    reply = asyncio.run(brain.respond("read my notes"))

    assert registry.invoked == [{"path": "D:/notes.txt", "limit": 10}]
    assert reply.tool_calls[0].ok
    assert any("corrected" in item for item in reply.metadata["repairs"])


def test_a_wrong_argument_key_is_dropped_and_the_call_still_succeeds():
    registry = _registry()
    brain, _fake = _brain(
        registry,
        [
            _tool_call("read_file", {"path": "D:/notes.txt", "filepath": "D:/notes.txt"}),
            {"message": {"content": "Done."}},
        ],
    )

    reply = asyncio.run(brain.respond("read my notes"))

    assert registry.invoked == [{"path": "D:/notes.txt", "limit": 10}]
    assert reply.tool_calls[0].ok


def test_an_invented_tool_is_refused_without_invoking_anything():
    registry = _registry()
    brain, _fake = _brain(
        registry,
        [
            _tool_call("delete_everything", {"target": "C:/"}),
            {"message": {"content": "I cannot do that."}},
        ],
    )

    reply = asyncio.run(brain.respond("wipe the disk"))

    assert registry.invoked == []
    assert reply.tool_calls == []
    assert any("unknown tool" in item for item in reply.metadata["repairs"])


def test_missing_arguments_trigger_a_schema_constrained_retry():
    """The layer that replaces parameters with enforcement.

    The first call omits the required 'path'. The repair round trip must
    carry a 'format' schema, and its answer must be used.
    """

    registry = _registry()
    brain, fake = _brain(
        registry,
        [
            _tool_call("read_file", {"limit": 5}),
            {"message": {"content": json.dumps({"path": "D:/notes.txt", "limit": 5})}},
            {"message": {"content": "Read it."}},
        ],
    )

    reply = asyncio.run(brain.respond("read my notes"))

    repair_request = fake.requests[1]
    assert "format" in repair_request, "retry must constrain the sampler"
    assert repair_request["format"]["required"] == ["path"]

    assert registry.invoked == [{"path": "D:/notes.txt", "limit": 5}]
    assert any("rebuilt under schema" in item for item in reply.metadata["repairs"])


def test_an_unrecoverable_call_reports_the_expected_form():
    registry = _registry()
    brain, _fake = _brain(
        registry,
        [
            _tool_call("read_file", {"limit": 5}),
            {"message": {"content": "{}"}},  # repair also omits path
            {"message": {"content": "I need a path."}},
        ],
    )

    reply = asyncio.run(brain.respond("read something"))

    assert registry.invoked == []
    assert any("unrecoverable" in item for item in reply.metadata["repairs"])


def test_a_clean_call_records_no_repairs():
    """The scaffolding must be invisible when the model gets it right."""

    registry = _registry()
    brain, _fake = _brain(
        registry,
        [
            _tool_call("read_file", {"path": "D:/notes.txt", "limit": 3}),
            {"message": {"content": "Done."}},
        ],
    )

    reply = asyncio.run(brain.respond("read my notes"))

    assert registry.invoked == [{"path": "D:/notes.txt", "limit": 3}]
    assert reply.metadata["repairs"] == []
