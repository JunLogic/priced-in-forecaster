"""Reader for GDELT 2.1 GKG 15-minute files (``<stamp>.gkg.csv.zip``).

Only these columns are used: 0 record id, 1 DATE (processing time), 3 source name, 4 URL, 11 persons, 13
organisations, 16 dates mentioned in the text (kept for the forward-reference scan), 25 translation info,
26 extras XML (PAGE_TITLE). The first-seen time of every row is the FILE STAMP; ``DATE`` is checked against it.
"""

from __future__ import annotations

import html
import io
import re
import zipfile
from dataclasses import dataclass
from typing import Iterator, Optional

_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)


@dataclass
class GkgRow:
    record_id: str
    date: str  # 14-digit DATE column, as written
    domain: str
    url: str
    title: str
    persons: str
    orgs: str
    mentioned_dates: str
    translated: bool


def parse_line(line: str) -> Optional[GkgRow]:
    f = line.rstrip("\r\n").split("\t")
    if len(f) < 5 or not f[4]:
        return None
    m = _TITLE.search(f[26]) if len(f) > 26 else None
    title = html.unescape(m.group(1)).strip() if m else ""
    g = lambda i: f[i] if len(f) > i else ""  # noqa: E731
    return GkgRow(f[0], f[1], f[3], f[4], title, g(11), g(13), g(16), bool(g(25).strip()))


def read_zip_bytes(data: bytes) -> Iterator[GkgRow]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            with z.open(name) as fh:
                for raw in io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="\n"):
                    row = parse_line(raw)
                    if row is not None:
                        yield row


def url_date(url: str) -> Optional[str]:
    """A date written in the URL path (``/2026/01/09/``, ``2026-01-09``, ``20260109``), as ``YYYY-MM-DD``. Untrusted
    metadata: used only by the post-as-of scan, never to decide first-seen."""
    m = re.search(r"(?<!\d)(20\d\d)[/_-]?(0[1-9]|1[0-2])[/_-]?(0[1-9]|[12]\d|3[01])(?!\d)", url)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None
