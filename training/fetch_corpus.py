"""Fetching the bulk language data Kora has never had.

Her existing corpus is 5,534 tokens of hand-written persona dialogue. It
is the right *voice* and hopelessly the wrong *volume*: at 677k
parameters she wants roughly 13.5M tokens to train properly, and at the
5M-parameter size worth trying overnight, roughly 105M. Nothing on this
machine supplies that, so it gets downloaded.

Bulk text lands in ``datasets/sources/``, deliberately *not* in
``datasets/raw/``. ``training.build_corpus`` repeats everything in raw/
eight times over to squeeze more training windows out of a tiny corpus -
correct for 5,000 tokens, catastrophic for 100,000,000. The two kinds of
data want opposite handling, so they live in different directories:

    datasets/raw, conversations, corrections  ->  who Kora is  (repeated)
    datasets/sources                          ->  how English works (once)

Run it:

    python -m training.fetch_corpus              # every source
    python -m training.fetch_corpus --only tinystories_valid
    python -m training.fetch_corpus --list

Every source is capped, streamed, and skipped if already present, so an
interrupted run resumes by simply being run again. Nothing here is
automatic - Kora never fetches training data on her own.

Licensing: TinyStories is CDLA-Sharing-1.0, Wikipedia is CC BY-SA 4.0,
and Project Gutenberg texts are public domain in the US. All three are
free to train on; the Wikipedia and TinyStories terms ask for
attribution, which is what this docstring is.
"""

from __future__ import annotations

import argparse
import bz2
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from config.settings import DATASET_DIRECTORY

SOURCES_DIRECTORY = DATASET_DIRECTORY / "sources"

#: Read this much at a time when streaming. Large enough that the loop
#: overhead is irrelevant, small enough that a cap is honoured promptly.
CHUNK_BYTES = 1 << 20

USER_AGENT = "KoraOS/1.0 (corpus fetch for a local language model)"

#: Project Gutenberg texts, chosen for range rather than favourites: some
#: dialogue-heavy, some descriptive, some plain-spoken, some ornate.
GUTENBERG_IDS: tuple[int, ...] = (
    11, 16, 55, 64317, 84, 98, 158, 174, 345, 1080, 1342, 1400, 1661, 2542, 2701,
)


@dataclass(frozen=True)
class Source:
    """One downloadable corpus, and how to turn it into plain text."""

    name: str
    url: str
    normalizer: str
    #: Ceiling on *output* text, in bytes. Compressed sources expand, so
    #: capping the download would cap the wrong number.
    max_output_bytes: int
    description: str


SOURCES: tuple[Source, ...] = (
    Source(
        name="tinystories_valid",
        url=(
            "https://huggingface.co/datasets/roneneldan/TinyStories/"
            "resolve/main/TinyStoriesV2-GPT4-valid.txt"
        ),
        normalizer="tinystories",
        max_output_bytes=25 * 1024**2,
        description="Simple, clean, consistent English. ~5M tokens.",
    ),
    Source(
        name="tinystories_train",
        url=(
            "https://huggingface.co/datasets/roneneldan/TinyStories/"
            "resolve/main/TinyStoriesV2-GPT4-train.txt"
        ),
        normalizer="tinystories",
        max_output_bytes=250 * 1024**2,
        description="A 250 MB slice of the 2.1 GB set. Stories are independent, "
                    "so a prefix is as good as a sample.",
    ),
    Source(
        name="simplewiki",
        url=(
            "https://dumps.wikimedia.org/simplewiki/latest/"
            "simplewiki-latest-pages-articles.xml.bz2"
        ),
        normalizer="wikipedia",
        max_output_bytes=300 * 1024**2,
        description="Factual, neutral register. The closest match to how an "
                    "assistant should sound.",
    ),
    Source(
        name="gutenberg",
        url="",  # many small files; see _fetch_gutenberg
        normalizer="gutenberg",
        max_output_bytes=40 * 1024**2,
        description="Public-domain books. Rich and varied, register is dated.",
    ),
)


# --- Normalizers ------------------------------------------------------


def _clean_tinystories(text: str) -> str:
    """Turn the dataset's document separator into ordinary blank lines."""

    return text.replace("<|endoftext|>", "\n\n")


_GUTENBERG_START = re.compile(
    r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S
)
_GUTENBERG_END = re.compile(
    r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S
)


def _clean_gutenberg(text: str) -> str:
    """Drop the licence header and footer, keeping only the book."""

    start = _GUTENBERG_START.search(text)

    if start:
        text = text[start.end():]

    end = _GUTENBERG_END.search(text)

    if end:
        text = text[: end.start()]

    return text.strip()


# MediaWiki markup, removed in a deliberate order: templates and tables
# first (they nest and contain everything else), then links, then inline
# formatting. Imperfect by design - a language model tolerates the
# occasional stray brace far better than this file tolerates being a
# full wikitext parser.
_WIKI_COMMENT = re.compile(r"<!--.*?-->", re.S)
_WIKI_REF = re.compile(r"<ref[^>]*?/>|<ref.*?</ref>", re.S | re.I)
_WIKI_TAG = re.compile(r"<[^>]+>")
_WIKI_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_WIKI_PIPED_LINK = re.compile(r"\[\[[^\]|]*\|([^\]]*)\]\]")
_WIKI_PLAIN_LINK = re.compile(r"\[\[([^\]]*)\]\]")
_WIKI_EXTERNAL_LINK = re.compile(r"\[https?://\S+\s+([^\]]*)\]")
_WIKI_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
_WIKI_EMPHASIS = re.compile(r"'{2,5}")
_WIKI_LIST_PREFIX = re.compile(r"^[*#:;]+\s*", re.M)
_WIKI_BLANK_RUN = re.compile(r"\n{3,}")


def _strip_templates(text: str) -> str:
    """Remove {{...}} templates, innermost first so nesting unwinds."""

    previous = None

    while previous != text:
        previous = text
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)

    return text


#: Link namespaces that are layout, not prose, and are dropped whole.
_DROPPED_LINK_PREFIXES: frozenset[str] = frozenset({"file", "image", "category"})


def _strip_media_links(text: str) -> str:
    """Drop [[File:...]] links, honouring nested brackets.

    A regex cannot do this. Captions routinely contain their own links -
    ``[[File:x.jpg|thumb|A [[bird]] in flight]]`` - and any ``[^\\]]*``
    pattern stops at the first ``]``, deleting the opening of the file
    link and leaving the caption text and a stray ``]]`` behind as prose.
    That debris is what put lines like "flowers in April.]]" into the
    first extraction of this corpus.

    So this scans, counting bracket depth, and removes a span only once
    its true end is known.
    """

    out: list[str] = []
    index = 0
    length = len(text)

    while index < length:
        if not text.startswith("[[", index):
            out.append(text[index])
            index += 1
            continue

        depth = 1
        cursor = index + 2

        while cursor < length and depth:
            if text.startswith("[[", cursor):
                depth += 1
                cursor += 2
            elif text.startswith("]]", cursor):
                depth -= 1
                cursor += 2
            else:
                cursor += 1

        span = text[index:cursor]
        namespace = span[2:].split(":", 1)[0].strip().lower()

        # Unclosed brackets (depth never reached zero) are malformed
        # markup; keep the text rather than swallowing the rest of the
        # article.
        if depth == 0 and namespace in _DROPPED_LINK_PREFIXES:
            index = cursor
            continue

        out.append(span)
        index = cursor

    return "".join(out)


def _clean_wikipedia(text: str) -> str:
    text = _WIKI_COMMENT.sub("", text)
    text = _WIKI_REF.sub("", text)
    text = _strip_templates(text)
    text = _WIKI_TABLE.sub("", text)
    # Media links first, with real bracket matching, so the piped-link
    # regex below never sees a half-eaten [[File:...]] to mangle.
    text = _strip_media_links(text)
    text = _WIKI_PIPED_LINK.sub(r"\1", text)
    text = _WIKI_PLAIN_LINK.sub(r"\1", text)
    text = _WIKI_EXTERNAL_LINK.sub(r"\1", text)
    text = _WIKI_HEADING.sub(r"\1", text)
    text = _WIKI_EMPHASIS.sub("", text)
    text = _WIKI_TAG.sub("", text)
    text = _WIKI_LIST_PREFIX.sub("", text)

    return _WIKI_BLANK_RUN.sub("\n\n", text).strip()


# --- Fetching ---------------------------------------------------------


def _stream_download(url: str, destination: Path, max_bytes: int) -> int:
    """Download to ``destination``, stopping at ``max_bytes``."""

    import httpx

    written = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")

    with httpx.Client(
        timeout=120.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()

            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    handle.write(chunk)
                    written += len(chunk)

                    print(f"    {written / 1024**2:,.0f} MB", end="\r", flush=True)

                    if written >= max_bytes:
                        break

    # Rename only once the bytes are actually on disk, so an interrupted
    # run never leaves a truncated file looking complete.
    partial.replace(destination)

    return written


def _wiki_pages(archive: Path) -> Iterator[str]:
    """Yield article text from a MediaWiki XML dump, streaming."""

    import xml.etree.ElementTree as ElementTree

    with bz2.open(archive, "rb") as handle:
        for event, element in ElementTree.iterparse(handle, events=("end",)):
            tag = element.tag.rsplit("}", 1)[-1]

            if tag != "page":
                continue

            namespace = element.findtext("./{*}ns")
            text = element.findtext("./{*}revision/{*}text")

            # ns 0 is articles. Everything else is talk pages, user
            # pages, and templates - not prose worth training on.
            if namespace == "0" and text and not text.lstrip().lower().startswith(
                "#redirect"
            ):
                yield text

            # iterparse keeps the whole tree otherwise, which on a 338 MB
            # dump means running the machine out of memory.
            element.clear()


def _fetch_wikipedia(source: Source, output: Path) -> int:
    archive = SOURCES_DIRECTORY / "simplewiki-latest.xml.bz2"

    if not archive.exists():
        print(f"  downloading dump ({source.url.rsplit('/', 1)[-1]})")
        _stream_download(source.url, archive, 400 * 1024**2)
        print()

    print("  extracting articles")
    written = 0

    with output.open("w", encoding="utf-8") as handle:
        for raw in _wiki_pages(archive):
            cleaned = _clean_wikipedia(raw)

            # Stubs are mostly infobox residue once markup is stripped.
            if len(cleaned) < 200:
                continue

            handle.write(cleaned + "\n\n")
            written += len(cleaned) + 2

            if written >= source.max_output_bytes:
                break

            if written % (10 * 1024**2) < 1000:
                print(f"    {written / 1024**2:,.0f} MB", end="\r", flush=True)

    print(f"    {written / 1024**2:,.0f} MB")

    return written


def _fetch_gutenberg(source: Source, output: Path) -> int:
    import httpx

    written = 0

    with httpx.Client(
        timeout=60.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client, output.open("w", encoding="utf-8") as handle:
        for book_id in GUTENBERG_IDS:
            url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

            try:
                response = client.get(url)
                response.raise_for_status()
            except Exception as error:
                print(f"    skipped {book_id}: {type(error).__name__}")
                continue

            # Decode explicitly. Gutenberg serves UTF-8 but does not
            # always say so, and httpx then falls back to latin-1 -
            # which turns every curly quote into "â€™" and teaches the
            # model mojibake as if it were English.
            cleaned = _clean_gutenberg(
                response.content.decode("utf-8", errors="replace")
            )
            handle.write(cleaned + "\n\n")
            written += len(cleaned) + 2
            print(f"    {book_id}: {len(cleaned) / 1024:,.0f} KB")

            if written >= source.max_output_bytes:
                break

    return written


def _fetch_plain(source: Source, output: Path) -> int:
    """Download a plain-text source and normalize it in place."""

    raw = output.with_suffix(".raw")
    _stream_download(source.url, raw, source.max_output_bytes)
    print()

    text = raw.read_text(encoding="utf-8", errors="replace")

    if source.normalizer == "tinystories":
        text = _clean_tinystories(text)

    output.write_text(text, encoding="utf-8")
    raw.unlink(missing_ok=True)

    return len(text.encode("utf-8"))


def fetch(source: Source) -> int:
    """Fetch one source, skipping it if the output already exists."""

    output = SOURCES_DIRECTORY / f"{source.name}.txt"

    if output.exists():
        size = output.stat().st_size
        print(f"{source.name}: already present ({size / 1024**2:,.1f} MB), skipping")
        return size

    print(f"{source.name}: {source.description}")
    SOURCES_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if source.normalizer == "wikipedia":
        written = _fetch_wikipedia(source, output)
    elif source.normalizer == "gutenberg":
        written = _fetch_gutenberg(source, output)
    else:
        written = _fetch_plain(source, output)

    print(f"  wrote {written / 1024**2:,.1f} MB to {output}")

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Download bulk training text.")
    parser.add_argument("--only", action="append", help="Fetch just this source.")
    parser.add_argument("--list", action="store_true", help="Show sources and exit.")
    arguments = parser.parse_args()

    if arguments.list:
        for source in SOURCES:
            cap = source.max_output_bytes / 1024**2
            print(f"{source.name:<20} up to {cap:>6,.0f} MB   {source.description}")
        return 0

    selected = SOURCES

    if arguments.only:
        wanted = set(arguments.only)
        selected = tuple(s for s in SOURCES if s.name in wanted)

        if not selected:
            print(f"No source matches {sorted(wanted)}.")
            return 1

    total = 0

    for source in selected:
        total += fetch(source)
        print()

    print(f"Total corpus on disk: {total / 1024**2:,.1f} MB")
    print(f"Roughly {total / 4 / 1e6:,.0f}M tokens at ~4 bytes per token.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
