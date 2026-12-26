"""Fetch openly licensed papers and their plain-language digests from eLife."""

import html
import json
import re
import time
import urllib.request
from pathlib import Path

API = "https://api.elifesciences.org"
OPEN_LICENSES = ("CC-BY-4.0", "CC0-1.0")
SKIPPED_SECTIONS = ("materials and methods", "methods", "method")


def fetch(path: str, cache: Path = Path("data/cache")) -> dict:
    file = cache / (re.sub(r"\W+", "_", path) + ".json")
    if not file.exists():
        with urllib.request.urlopen(f"{API}/{path}", timeout=60) as response:
            data = response.read()
        cache.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        time.sleep(0.5)
    return json.loads(file.read_text())


def paper_text(article: dict) -> str:
    """Title, abstract and body as plain text, without references or methods."""
    parts = [title(article), "Abstract", *_blocks(article["abstract"]["content"])]
    for section in article["body"]:
        if section.get("title", "").strip().lower() not in SKIPPED_SECTIONS:
            parts += _blocks([section])
    return "\n\n".join(parts)


def title(article: dict) -> str:
    return _plain(article["title"])


def record(article: dict, subject: str) -> dict:
    """What we keep about a paper, including who to credit and under which license."""
    return {
        "id": article["id"],
        "title": title(article),
        "subject": subject,
        "authors": article["authorLine"],
        "doi": article["doi"],
        "published": article["published"][:10],
        "license": article["copyright"]["license"],
        "words": len(paper_text(article).split()),
    }


def digest_text(article: dict) -> str:
    return "\n\n".join(_blocks(article["digest"]["content"]))


def _blocks(content: list[dict]) -> list[str]:
    """Headings, paragraphs and list items in reading order. Skips figures and tables."""
    out = []
    for block in content:
        if isinstance(block, str):
            out.append(_plain(block))
        elif block["type"] == "paragraph":
            out.append(_plain(block["text"]))
        elif block["type"] == "section":
            out += [_plain(block["title"]), *_blocks(block["content"])]
        elif block["type"] == "list":
            for item in block["items"]:
                out += _blocks(item if isinstance(item, list) else [item])
    return out


def _plain(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", markup)).strip()
