"""Kora's one capability whose input a stranger wrote.

The tests are grouped the way the risk is: what the gate refuses before
a socket is ever opened, what happens when an approved request is
redirected somewhere Ella never saw, and whether the text that comes
back is actually readable.

No test here touches the network. Responses are served by
``httpx.MockTransport``, injected by monkeypatching ``httpx.Client`` -
``fetch_url`` imports httpx inside the function, matching the lazy-import
style in the other capability modules, so patching the attribute is
enough.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from kora_os.capabilities.registry import CapabilityRegistry
from kora_os.capabilities.web import _TextExtractor, build_capabilities, fetch_url
from kora_os.permissions.gate import (
    PermissionGate,
    Tier,
    classify_arguments,
    classify_url,
)
from kora_os.settings import MAX_WEB_FETCH_BYTES, PORT


class _SilentAudit:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def record(self, **kwargs) -> dict:
        self.entries.append(kwargs)
        return kwargs


def _gate(confirm=None, autonomy: str = "guarded") -> PermissionGate:
    return PermissionGate(audit=_SilentAudit(), confirm=confirm, autonomy=autonomy)


async def _resolve(value: bool) -> bool:
    return value


@pytest.fixture
def serve(monkeypatch):
    """Route every request through a handler instead of the network."""

    def _install(handler):
        real_client = httpx.Client

        def client_with_mock(**kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_client(**kwargs)

        monkeypatch.setattr(httpx, "Client", client_with_mock)

    return _install


# --- What never reaches a socket -------------------------------------


def test_file_url_is_refused():
    """The bypass this classifier exists for.

    An argument named `url` is not inspected by the path patterns, so
    without this a file:// URL would read a private key at AUTO tier.
    """

    tier, label = classify_url("file:///C:/Users/example/.ssh/id_rsa")

    assert tier is Tier.NEVER
    assert "file" in label


@pytest.mark.parametrize(
    "url",
    [
        "data:text/html,<h1>hi</h1>",
        "ftp://example.com/secrets.txt",
        "gopher://example.com",
        "javascript:alert(1)",
        "not-a-url-at-all",
    ],
)
def test_only_http_and_https_are_fetchable(url):
    tier, _label = classify_url(url)

    assert tier is Tier.NEVER


def test_koras_own_api_is_never_fetchable():
    """A capability that can drive the permission server has escaped it."""

    tier, label = classify_url(f"http://127.0.0.1:{PORT}/api/status")

    assert tier is Tier.NEVER
    assert "control API" in label


def test_localhost_on_another_port_is_confirm_not_never():
    """Fetching your own dev server is normal - Ella just gets told."""

    tier, label = classify_url("http://localhost:3000/index.html")

    assert tier is Tier.CONFIRM
    assert "loopback" in label


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://192.168.1.10/admin", "private network address"),
        ("http://10.0.0.5/", "private network address"),
        ("http://169.254.169.254/latest/meta-data/", "link-local address"),
        ("http://printer.local/status", "local network name"),
    ],
)
def test_private_and_metadata_addresses_are_labelled(url, expected):
    tier, label = classify_url(url)

    assert tier is Tier.CONFIRM
    assert label == expected


def test_ordinary_public_url_does_not_escalate():
    tier, label = classify_url("https://docs.python.org/3/library/html.parser.html")

    assert tier is Tier.AUTO
    assert label == ""


def test_credentials_in_a_url_escalate():
    tier, _label = classify_url("https://user:hunter2@example.com/dashboard")

    assert tier is Tier.CONFIRM


def test_token_in_a_query_string_escalates():
    tier, label = classify_url("https://api.example.com/v1/me?access_token=abc123")

    assert tier is Tier.CONFIRM
    assert "token" in label


def test_classify_arguments_inspects_url_keys():
    tier, _label = classify_arguments({"url": "file:///etc/shadow"})

    assert tier is Tier.NEVER


def test_strongest_escalation_wins_across_arguments():
    """Iteration order must not decide the verdict."""

    tier, _label = classify_arguments(
        {"path": "D:/Project-Kora/.env", "target": "C:/Users/example/.ssh/id_rsa"}
    )

    assert tier is Tier.NEVER


# --- Tier and autonomy -----------------------------------------------


def test_fetch_url_is_declared_confirm():
    capability = build_capabilities()[0]

    assert capability.name == "fetch_url"
    assert capability.tier is Tier.CONFIRM


def test_fetch_url_keeps_asking_at_every_autonomy_level():
    """A request cannot be un-sent, so no autonomy level releases it."""

    for level in ("guarded", "trusted", "full"):
        gate = _gate(autonomy=level)

        assert gate.apply_autonomy("fetch_url", Tier.CONFIRM) is Tier.CONFIRM, level


def test_fetch_url_is_denied_with_no_approver(serve):
    """Fails closed: no GUI attached means no fetch, not a silent fetch."""

    requests_made = []

    def handler(request):
        requests_made.append(request.url)
        return httpx.Response(200, text="should never be fetched")

    serve(handler)

    registry = CapabilityRegistry(_gate(confirm=None))
    registry.register_all(build_capabilities())

    result = asyncio.run(registry.invoke("fetch_url", {"url": "https://example.com"}))

    assert not result.ok
    assert requests_made == [], "denied capability must not open a connection"


def test_approval_card_leads_with_the_host():
    capability = build_capabilities()[0]

    summary = capability.summary_for(
        {"url": "https://en.wikipedia.org/wiki/Some_Very_Long_Article_Title_Here"}
    )

    assert "en.wikipedia.org" in summary


# --- Redirects: approval does not transfer ---------------------------


def test_redirect_to_koras_own_api_is_refused(serve):
    """The attack the manual redirect loop exists to stop."""

    def handler(request):
        if request.url.host == "example.com":
            return httpx.Response(
                302, headers={"location": f"http://127.0.0.1:{PORT}/api/status"}
            )
        return httpx.Response(200, text="control plane reached")

    serve(handler)

    with pytest.raises(PermissionError, match="redirect"):
        fetch_url("https://example.com/start")


def test_redirect_to_a_private_address_is_refused(serve):
    def handler(request):
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://192.168.1.1/"})
        return httpx.Response(200, text="router admin page")

    serve(handler)

    with pytest.raises(PermissionError):
        fetch_url("https://example.com/start")


def test_ordinary_redirect_is_followed_and_recorded(serve):
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://example.com/new"})
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><title>Moved</title><body><p>Here</p></body></html>",
        )

    serve(handler)

    result = fetch_url("https://example.com/old")

    assert result["title"] == "Moved"
    assert "Here" in result["text"]
    assert result["redirect_chain"] == ["https://example.com/old"]


def test_relative_redirects_resolve(serve):
    def handler(request):
        if request.url.path == "/a":
            return httpx.Response(302, headers={"location": "/b"})
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, text="arrived"
        )

    serve(handler)

    assert fetch_url("https://example.com/a")["text"] == "arrived"


def test_redirect_loop_gives_up(serve):
    def handler(request):
        return httpx.Response(302, headers={"location": "https://example.com/loop"})

    serve(handler)

    with pytest.raises(ValueError, match="redirects"):
        fetch_url("https://example.com/loop")


def test_redirect_without_a_location_is_an_error_not_a_body(serve):
    def handler(request):
        return httpx.Response(302, text="no location header here")

    serve(handler)

    with pytest.raises(ValueError, match="Location"):
        fetch_url("https://example.com/broken")


# --- What comes back --------------------------------------------------


def test_html_is_reduced_to_readable_text(serve):
    page = """
    <html>
      <head>
        <title>Kora Test Page</title>
        <style>body { color: red; }</style>
        <script>var secret = "should not appear";</script>
      </head>
      <body>
        <h1>Heading</h1>
        <p>First paragraph.</p>
        <p>Second &amp; last.</p>
      </body>
    </html>
    """

    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/html"}, text=page)

    serve(handler)

    result = fetch_url("https://example.com")

    assert result["title"] == "Kora Test Page"
    assert "should not appear" not in result["text"]
    assert "color: red" not in result["text"]
    assert "Second & last." in result["text"]
    assert "Heading\nFirst paragraph." in result["text"]


def test_non_text_responses_are_described_not_decoded(serve):
    def handler(request):
        return httpx.Response(
            200, headers={"content-type": "image/jpeg"}, content=b"\xff\xd8\xff\xe0junk"
        )

    serve(handler)

    result = fetch_url("https://example.com/photo.jpg")

    assert result["text"] is None
    assert "image/jpeg" in result["note"]


def test_body_is_capped_while_streaming(serve):
    """The cap must not trust Content-Length, so it is checked per chunk."""

    def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/plain", "content-length": "10"},
            content=b"x" * (MAX_WEB_FETCH_BYTES * 2),
        )

    serve(handler)

    result = fetch_url("https://example.com/huge")

    assert result["truncated"]
    assert len(result["text"]) <= MAX_WEB_FETCH_BYTES


def test_max_chars_is_respected(serve):
    def handler(request):
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, text="abcdefghij" * 100
        )

    serve(handler)

    result = fetch_url("https://example.com", max_chars=25)

    assert len(result["text"]) == 25
    assert result["truncated"]


def test_http_errors_surface(serve):
    def handler(request):
        return httpx.Response(404, text="nope")

    serve(handler)

    with pytest.raises(httpx.HTTPStatusError):
        fetch_url("https://example.com/missing")


def test_registry_reports_a_failed_fetch_as_an_error(serve):
    """A dead link is an error Kora can explain, not a crash."""

    def handler(request):
        raise httpx.ConnectError("name resolution failed")

    serve(handler)

    registry = CapabilityRegistry(_gate(lambda request: _resolve(True)))
    registry.register_all(build_capabilities())

    result = asyncio.run(
        registry.invoke("fetch_url", {"url": "https://no-such-host.example"})
    )

    assert not result.ok
    assert "ConnectError" in (result.error or "")


def test_honest_user_agent_is_sent(serve):
    """Kora does not impersonate a browser to get past a bot check."""

    seen = {}

    def handler(request):
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="ok")

    serve(handler)
    fetch_url("https://example.com")

    assert seen["ua"].startswith("KoraOS/")
    assert "Mozilla" not in seen["ua"]


# --- The extractor on its own ----------------------------------------


def test_extractor_survives_unbalanced_tags():
    """Real pages close tags they never opened; text must not vanish."""

    parser = _TextExtractor()
    parser.feed("</script></style><p>still here</p>")
    parser.close()

    assert "still here" in parser.text()


def test_extractor_collapses_runs_of_spaces():
    parser = _TextExtractor()
    parser.feed("<p>lots   of    space</p>")
    parser.close()

    assert parser.text() == "lots of space"


def test_extractor_keeps_line_structure():
    """Spaces collapse, newlines do not.

    Indentation inside <pre> and the line breaks that separate list
    items are the difference between readable text and one long
    paragraph, so only horizontal whitespace is squeezed.
    """

    parser = _TextExtractor()
    parser.feed("<ul><li>first  item</li><li>second  item</li></ul>")
    parser.close()

    assert parser.text() == "first item\nsecond item"
