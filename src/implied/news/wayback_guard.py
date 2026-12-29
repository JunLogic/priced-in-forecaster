"""Prompt 56's Wayback lessons as code (R2-R4, R6). Nothing in this corpus fetches from the Wayback Machine; these
guards exist so that any later article-text step cannot repeat the measured leaks:

* default replay URLs (``/web/<ts>/<url>``) and inexact ``id_`` timestamps are served from the NEAREST capture,
  before or after (measured: 52% of 60 pages were later than as-of, median 23 min, max 4.5 h);
* ``id_`` bodies are gzip (decode before scanning or hashing);
* a replayed page pulls in embedded assets (median 102) that come from other, possibly later, captures: never fetch them.
"""

from __future__ import annotations

import gzip
import re
from datetime import datetime
from html.parser import HTMLParser

from . import config as C

RAW = re.compile(r"^https://web\.archive\.org/web/(\d{14})id_/(https?://\S+)$")
ASSET_FETCH_ALLOWED = False  # R4: embedded scripts, styles, images, frames, XHR are never fetched


class WaybackRuleViolation(ValueError):
    """A request or response that breaks R2-R4. Never catch and continue."""


def validate_raw_url(url: str, cdx_timestamp: str, as_of: datetime) -> str:
    """R2: only ``https://web.archive.org/web/<exact CDX ts>id_/<original>``, with ts strictly before as_of."""
    m = RAW.match(url)
    if not m:
        raise WaybackRuleViolation(f"not a raw exact-timestamp URL (default replay or other form): {url}")
    if m.group(1) != cdx_timestamp:
        raise WaybackRuleViolation(f"timestamp {m.group(1)} is not the CDX capture timestamp {cdx_timestamp}")
    ts = datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=C.UTC)
    if ts >= as_of:
        raise WaybackRuleViolation(f"capture {ts.isoformat()} is not strictly before as_of {as_of.isoformat()}")
    return url


def refuse_redirect(status: int) -> None:
    """R3: the client never follows a 3xx; the item is dropped."""
    if 300 <= status < 400:
        raise WaybackRuleViolation(f"HTTP {status}: a redirect means a different capture; item not used")


def check_memento(memento_datetime: str, cdx_timestamp: str) -> None:
    ts = datetime.strptime(memento_datetime, "%a, %d %b %Y %H:%M:%S GMT").strftime("%Y%m%d%H%M%S")
    if ts != cdx_timestamp:
        raise WaybackRuleViolation(f"Memento-Datetime {ts} differs from CDX timestamp {cdx_timestamp}")


def decode_body(body: bytes) -> bytes:
    """R6: undo the archived gzip body whether or not a Content-Encoding header says so."""
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "iframe", "svg", "template"}

    def __init__(self):
        super().__init__()
        self.parts, self._skip, self.assets = [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if any(k in ("src", "srcset") for k, _ in attrs) or (tag == "link" and ("rel", "stylesheet") in attrs):
            self.assets += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def extract_text(html_bytes: bytes) -> tuple[str, int]:
    """R4: the document's own visible text only; returns (text, number of embedded assets that were NOT fetched)."""
    p = _Text()
    p.feed(decode_body(html_bytes).decode("utf-8", "replace"))
    return " ".join(p.parts), p.assets
