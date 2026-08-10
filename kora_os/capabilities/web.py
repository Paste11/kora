"""Reading a page from the web.

This is the only capability whose input is written by someone other than
Ella, and that shapes every decision in here.

**Tier.** ``CONFIRM``, not ``AUTO``. The posture in
``kora_os.permissions.gate`` is "read freely, confirm actions", and it
lists reaching the network as an action. A local file read is bounded by
a disk Ella owns; a URL is an open socket to a stranger, and a small
local model will occasionally produce one it read inside a document.
``fetch_url`` is deliberately left out of ``REVERSIBLE_CAPABILITIES``, so
it keeps asking at *every* autonomy level, ``full`` included - a request
cannot be un-sent, and the gate's rule that an unclassified CONFIRM
capability never inherits autonomy is exactly right here.

**Redirects are followed by hand.** The gate authorized *one* URL. A
server that answers with ``302 -> http://127.0.0.1:8765`` would otherwise
turn Ella's approval of a public page into a request against Kora's own
control API. Each hop is re-checked against :func:`classify_url` and
anything that would not have passed on its own is refused, so approval
never transfers to a destination Ella did not see.

**Nothing here trusts Content-Length.** The cap is enforced while
streaming, because the number a remote server reports about itself is
not evidence.

No new dependencies: ``httpx`` is already required for Ollama and Govee,
and the HTML is reduced to text with :mod:`html.parser` from the standard
library rather than adding BeautifulSoup for one function.
"""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

from kora_os.capabilities.registry import Capability
from kora_os.permissions.gate import Tier, classify_url
from kora_os.settings import (
    MAX_READ_BYTES,
    MAX_WEB_FETCH_BYTES,
    MAX_WEB_REDIRECTS,
    WEB_FETCH_TIMEOUT_SECONDS,
    WEB_USER_AGENT,
)

#: Content types Kora will turn into text. Anything else is reported by
#: type and size rather than decoded - a JPEG rendered as mojibake helps
#: nobody and costs a context window.
_TEXTUAL_TYPES: tuple[str, ...] = (
    "text/",
    "application/json",
    "application/xml",
    "application/xhtml",
    "application/javascript",
    "application/x-ndjson",
)

#: Dropped whole: their contents are code, not prose.
_INVISIBLE_TAGS: frozenset[str] = frozenset(
    {"script", "style", "noscript", "template", "svg", "canvas", "head"}
)

#: Tags that imply a line break when flattening to text, so paragraphs
#: and list items do not run together into one wall of words.
_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "div", "figure",
        "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li",
        "main", "nav", "ol", "p", "pre", "section", "table", "tr", "ul",
    }
)


class _TextExtractor(HTMLParser):
    """Flattens HTML to readable text, keeping the title separately."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str = ""
        self._chunks: list[str] = []
        self._invisible_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in _INVISIBLE_TAGS:
            self._invisible_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _INVISIBLE_TAGS:
            # Clamped at zero: malformed pages close tags they never
            # opened, and a negative depth would silently swallow the
            # rest of the document.
            self._invisible_depth = max(0, self._invisible_depth - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        # <title> lives inside <head>, which is invisible - so check it
        # before the depth test rather than after.
        if self._in_title:
            self.title = f"{self.title}{data}".strip()
            return

        if self._invisible_depth:
            return

        self._chunks.append(data)

    def text(self) -> str:
        """The collected text with runs of whitespace collapsed."""

        joined = "".join(self._chunks)
        lines = [" ".join(line.split()) for line in joined.splitlines()]

        return "\n".join(line for line in lines if line).strip()


def _decode(body: bytes, content_type: str) -> str:
    """Decode a response body using its declared charset, never failing."""

    charset = "utf-8"

    if "charset=" in content_type:
        charset = content_type.split("charset=", 1)[1].split(";")[0].strip(" \"'")

    try:
        return body.decode(charset, errors="replace")
    except LookupError:  # a charset name Python does not know
        return body.decode("utf-8", errors="replace")


def _is_textual(content_type: str) -> bool:
    return content_type.startswith(_TEXTUAL_TYPES)


def fetch_url(url: str, max_chars: int | None = None) -> dict[str, Any]:
    """Fetch one URL and return its readable text.

    Follows redirects manually so each hop is re-authorized, caps the
    body while streaming, and reduces HTML to text. Non-text responses
    come back described rather than decoded.
    """

    import httpx

    limit = int(max_chars) if max_chars else MAX_READ_BYTES
    limit = max(1, min(limit, MAX_READ_BYTES))

    current = str(url).strip()
    redirect_chain: list[str] = []

    with httpx.Client(
        follow_redirects=False,
        timeout=WEB_FETCH_TIMEOUT_SECONDS,
        headers={
            "User-Agent": WEB_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en",
        },
    ) as client:
        for hop in range(MAX_WEB_REDIRECTS + 1):
            tier, label = classify_url(current)

            if hop == 0:
                # The gate already ruled on this one; re-checking NEVER
                # is defence in depth for direct calls that bypass the
                # registry. A CONFIRM here was approved by Ella already.
                if tier is Tier.NEVER:
                    raise PermissionError(f"Refused: {label} is not fetchable.")
            elif tier is not Tier.AUTO:
                raise PermissionError(
                    f"Refused to follow a redirect to {label or 'a blocked address'} "
                    f"({current}). Approval covered {url}, not this. Ask again with "
                    "the new URL if that is really where you meant to go."
                )

            with client.stream("GET", current) as response:
                # Deliberately not response.is_redirect: httpx reports
                # False for a 3xx with no Location header, which would
                # send a redirect down the "decode the body" path
                # instead of surfacing a broken response.
                if httpx.codes.is_redirect(response.status_code):
                    location = response.headers.get("location", "").strip()

                    if not location:
                        raise ValueError(
                            f"{response.status_code} redirect with no Location header."
                        )

                    redirect_chain.append(current)
                    # Relative redirects are legal and common.
                    current = urljoin(current, location)
                    continue

                response.raise_for_status()

                content_type = response.headers.get("content-type", "").lower()

                if not _is_textual(content_type):
                    return {
                        "url": current,
                        "status": response.status_code,
                        "content_type": content_type or "unknown",
                        "text": None,
                        "note": (
                            "Not a text response, so nothing was decoded. "
                            f"Content-Type was '{content_type or 'unknown'}'."
                        ),
                        "redirect_chain": redirect_chain,
                    }

                body = bytearray()
                body_truncated = False

                for chunk in response.iter_bytes():
                    body.extend(chunk)

                    if len(body) >= MAX_WEB_FETCH_BYTES:
                        body_truncated = True
                        break

            raw = _decode(bytes(body), content_type)

            if "html" in content_type:
                parser = _TextExtractor()
                parser.feed(raw)
                parser.close()
                title = parser.title
                text = parser.text()
            else:
                title = ""
                text = raw.strip()

            text_truncated = len(text) > limit

            return {
                "url": current,
                "status": response.status_code,
                "content_type": content_type,
                "title": title or None,
                "text": text[:limit],
                "truncated": body_truncated or text_truncated,
                "redirect_chain": redirect_chain,
            }

    raise ValueError(
        f"Gave up after {MAX_WEB_REDIRECTS} redirects starting from {url}."
    )


def _summarize_fetch(arguments: dict[str, Any]) -> str:
    """The one line Ella sees on the approval card.

    Leads with the host, because the host is the decision. A full URL can
    be long enough to push its own domain off the end of the card, which
    is the one detail the approval is actually about.
    """

    raw = str(arguments.get("url", "")).strip()

    try:
        host = urlsplit(raw).hostname or raw
    except ValueError:
        host = raw

    return f"fetch a page from {host}"


def build_capabilities() -> list[Capability]:
    return [
        Capability(
            name="fetch_url",
            description=(
                "Fetch a web page and return its readable text. Call this when Ella "
                "asks about something you do not know, wants a page summarized, or "
                "asks you to check current information such as documentation, prices, "
                "or news. Returns the page title and text with HTML stripped. Only "
                "http and https URLs work; non-text responses are described rather "
                "than returned."
            ),
            tier=Tier.CONFIRM,
            input_schema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full http(s) URL to fetch.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": (
                            "Maximum characters of text to return. "
                            f"Default and ceiling are {MAX_READ_BYTES}."
                        ),
                    },
                },
                "required": ["url"],
            },
            handler=fetch_url,
            summarize=_summarize_fetch,
        ),
    ]
