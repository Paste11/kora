"""Kora must not leave several GB of model resident on a 15.6 GB machine.

Ollama's default keep_alive is 5 minutes. On this hardware that means
every question makes the whole computer slow for five minutes afterwards,
because ~4.4 GB sits idle while Windows compresses and swaps to cope.
"""

from __future__ import annotations

import asyncio

from kora_os.brains.ollama_brain import OllamaBrain, to_ollama_tools
from kora_os.settings import OLLAMA_KEEP_ALIVE


class _Registry:
    def tool_definitions(self):
        return []

    async def invoke(self, name, arguments):
        raise AssertionError("should not be called")


def test_keep_alive_is_shorter_than_ollamas_default():
    """Anything at or above 5 minutes defeats the point."""

    value = OLLAMA_KEEP_ALIVE

    assert value not in ("", None)

    # Accept "30s", "1m", or 0 - reject the 5m default and anything longer.
    if isinstance(value, str) and value.endswith("s"):
        assert int(value[:-1]) <= 120
    elif isinstance(value, str) and value.endswith("m"):
        assert int(value[:-1]) <= 2
    else:
        assert int(value) <= 120


def test_requests_carry_keep_alive():
    """The setting is worthless unless it is actually sent."""

    sent: dict = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "ok"}}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, url, json=None):
            sent.update(json or {})
            return _Response()

    brain = OllamaBrain(_Registry())
    brain._client = lambda: _Client()

    asyncio.run(brain.respond("hello"))

    assert "keep_alive" in sent, "every request must set keep_alive"
    assert sent["keep_alive"] == OLLAMA_KEEP_ALIVE


def test_unload_requests_immediate_release():
    sent: dict = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, url, json=None):
            sent.update(json or {})
            return _Response()

    brain = OllamaBrain(_Registry())
    brain._client = lambda: _Client()

    assert asyncio.run(brain.unload())
    assert sent["keep_alive"] == 0, "shutdown must release the model at once"


def test_tool_schema_conversion_is_lossless():
    tool_schemas = [{
        "name": "read_file",
        "description": "Read a file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }]

    converted = to_ollama_tools(tool_schemas)

    assert converted[0]["type"] == "function"
    assert converted[0]["function"]["name"] == "read_file"
    assert converted[0]["function"]["parameters"] == tool_schemas[0]["input_schema"]
