"""Leak audit for a time-bounded news context arm (Prompt 56). PROPOSAL SUPPORT ONLY: no model, no truth.

For a seeded sample of Kalshi TRAIN tasks (titles and as-of dates only) it asks two archives what a forecaster could
have read before the task's as-of time, and measures how a careless fetch would leak:

(a) Wayback Machine: for each of three fixed front pages, the last 200 capture strictly before as-of (CDX API), the
    raw capture fetched as ``/web/<exact ts>id_/<url>`` with redirects refused, and two careless variants that are
    only *asked* where they would redirect (the Location header is read, never followed): the default replay URL at
    the as-of timestamp and the ``id_`` URL at the as-of timestamp.
(b) GDELT DOC 2.0 API: title keywords, end date the second before as-of. Article metadata only; no article is fetched.

As-of is 00:00:00 UTC of the task's as-of date (``TaskBuilder`` draws whole days). Every capture or article must be
strictly earlier. The fetched text is scanned for dates on or after as-of and for outcome words next to title
keywords.

What is written:
- ``runs/news_audit/raw/``: fetched captures and API answers (git-ignored; never committed: copyrighted text).
- ``runs/news_audit/audit_full.jsonl``: every row, with short text snippets around flagged dates (git-ignored).
- ``docs/build/NEWS_AUDIT_<date>.md`` (``render``): metadata and hashes only.

Reads only ``task_id``, ``event_id``, ``as_of``, ``split``, ``category`` and the question title from the distill
dataset; every other field (including ``target_p``, the post-as-of price) is dropped as each line is parsed.
No database is opened. The sample passes the D-54 training guard before any request is sent.

    python scripts/posthoc/news_audit.py run      # network; ~260 requests, ~15 min
    python scripts/posthoc/news_audit.py ccnews   # Common Crawl CC-NEWS index reachability (no WARC download)
    python scripts/posthoc/news_audit.py render   # writes the committed table from runs/news_audit/
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from implied.forecaster.exclusions import check_events, check_ids  # noqa: E402

DATASET = Path(r"E:\priced-in-pc\priced-in-ddata\runs\distill_data\dataset.jsonl")
OUT = REPO / "runs" / "news_audit"
SEED, N_TASKS = 0, 20
D49 = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)  # no data on or after this (D-49)
USER_AGENT = "news-audit-research/0.1"  # generic: no personal details
# Fixed before any fetch: a US wire service, an international broadcaster, a business/markets outlet.
FRONT_PAGES = ("https://apnews.com/", "https://www.bbc.com/news", "https://www.cnbc.com/")
KEEP = ("task_id", "event_id", "as_of", "split", "category")
WAYBACK_PAUSE, GDELT_PAUSE = 1.5, 6.0  # seconds between requests (GDELT asks for >= 5 s)

STOP = set("""will the a an of in on at by for to be is are was were than more less above below before after
between from with and or not any its it this that as into over under during end yes no who what which when where how
does do did has have had get gets each per out up down least most new other""".split())
OUTCOME_WORDS = ("won", "wins", "winner", "defeated", "defeats", "elected", "re-elected", "concede", "concedes",
                 "conceded", "declared", "projected winner", "resolved", "approved", "passed", "signed into law",
                 "confirmed", "announced", "cut rates", "raised rates", "held rates", "final result")

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|" \
       r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
RE_MDY = re.compile(_MON + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d\d)\b", re.I)
RE_DMY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + _MON + r"\.?,?\s+(20\d\d)\b", re.I)
RE_ISO = re.compile(r"\b(20\d\d)-(0[1-9]|1[0-2])-([0-2]\d|3[01])(?:[T ](\d\d):(\d\d))?")
RE_WB_TS = re.compile(r"/web/(\d{14})(?:[a-z]{2}_)?/")
RE_EMBED = re.compile(r"<(script|img|iframe|link|source|video|audio|embed|object)\b[^>]*?\b(src|href|srcset|data)=",
                      re.I)


# ---------------------------------------------------------------- pure helpers (tested)

def cutoff_of(as_of: str) -> dt.datetime:
    """The task's as-of instant: 00:00:00 UTC of the as-of date. Content must be strictly earlier."""
    d = dt.date.fromisoformat(as_of[:10])
    return dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc)


def ts14(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y%m%d%H%M%S")


def parse_ts14(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)


def title_of(prompt: str) -> Optional[str]:
    """The question title from a distill prompt (the JSON block after the instruction). Clues are not kept."""
    i = prompt.find("{")
    try:
        return json.loads(prompt[i:])["question"] if i >= 0 else None
    except (ValueError, KeyError, TypeError):
        return None


def strip_row(d: dict) -> dict:
    """Only the fields the audit may read; everything else (target_p, prices, clues) is dropped here."""
    row = {k: d.get(k) for k in KEEP}
    row["title"] = title_of(d.get("prompt") or "")
    return row


def market_id_of(task_id: str) -> str:
    """``masked:kalshi:GOVPARTYKY-27-D:2026-02-08:h7`` -> ``kalshi:GOVPARTYKY-27-D``."""
    parts = task_id.split(":")
    return f"{parts[1]}:{parts[2]}"


def sample_tasks(lines: Iterable[str], n: int = N_TASKS, seed: int = SEED) -> list[dict]:
    """Seeded sample of Kalshi TRAIN tasks dated before D-49, after the D-54 guard. Titles and as-of dates only."""
    pool = []
    for line in lines:
        if not line.strip():
            continue
        row = strip_row(json.loads(line))
        if row["split"] != "train" or ":kalshi:" not in (row["task_id"] or "") or not row["title"]:
            continue
        if cutoff_of(row["as_of"]) >= D49:
            continue
        pool.append(row)
    pool.sort(key=lambda r: r["task_id"])
    picked = random.Random(seed).sample(pool, n)
    check_events([r["event_id"] for r in picked], "news_audit.sample_tasks")
    check_ids([market_id_of(r["task_id"]) for r in picked], "news_audit.sample_tasks")
    return picked


def title_keywords(title: str, k: int = 4) -> list[str]:
    """Content words of the market title, in order, at most k. Title only: nothing chosen with hindsight."""
    words = re.findall(r"[A-Za-z][A-Za-z.'&]*[A-Za-z]|\d{3,}", title)
    out = []
    for w in words:
        lw = w.lower().strip(".'")
        if lw in STOP or len(lw) < 3 or lw in out or re.fullmatch(r"20\d\d", lw):  # years add nothing to a query
            continue
        out.append(lw)
        if len(out) == k:
            break
    return out


def last_before(rows: list[list[str]], cutoff: dt.datetime) -> Optional[dict]:
    """The latest CDX row (header row first) with status 200 and timestamp strictly before cutoff."""
    if not rows:
        return None
    head, body = rows[0], rows[1:]
    best = None
    for r in body:
        d = dict(zip(head, r))
        if d.get("statuscode") != "200" or parse_ts14(d["timestamp"]) >= cutoff:
            continue
        if best is None or d["timestamp"] > best["timestamp"]:
            best = d
    return best


def raw_url(ts: str, original: str) -> str:
    return f"https://web.archive.org/web/{ts}id_/{original}"


def location_ts(location: Optional[str]) -> Optional[str]:
    m = RE_WB_TS.search(location or "")
    return m.group(1) if m else None


class RedirectRefused(RuntimeError):
    """A raw fetch was redirected to another capture time: never follow it."""


def check_raw_redirect(status: int, location: Optional[str], ts: str) -> None:
    if 300 <= status < 400:
        to = location_ts(location)
        raise RedirectRefused(f"raw capture {ts} redirected to {to or location!r}: refused")


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.depth = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth and data.strip():
            self.parts.append(data.strip())


def visible_text(page: str) -> str:
    p = _Text()
    try:
        p.feed(page)
        p.close()
    except Exception:  # malformed markup: fall back to a crude strip
        return html.unescape(re.sub(r"<[^>]+>", " ", page))
    return "\n".join(p.parts)


def count_embedded(page: str) -> int:
    """Embedded resources (scripts, images, frames, styles...). The audit never fetches them; a news arm strips them."""
    return len(RE_EMBED.findall(page))


def _mk(y: int, m: int, d: int) -> Optional[dt.date]:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str, iso: bool = True) -> list[tuple[dt.date, int, str]]:
    """(date, offset, matched string) for month-name dates with a year, and ISO dates if ``iso``."""
    out = []
    for m in RE_MDY.finditer(text):
        d = _mk(int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2)))
        if d:
            out.append((d, m.start(), m.group(0)))
    for m in RE_DMY.finditer(text):
        d = _mk(int(m.group(3)), MONTHS[m.group(2)[:3].lower()], int(m.group(1)))
        if d:
            out.append((d, m.start(), m.group(0)))
    if iso:
        for m in RE_ISO.finditer(text):
            d = _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if d:
                out.append((d, m.start(), m.group(0)))
    return out


def date_flags(text: str, cutoff: dt.datetime, iso: bool = True, snip: int = 60) -> dict:
    """Dates on the as-of day (usually a time-zone artefact: the cutoff is 00:00 UTC) and dates after it."""
    day = cutoff.date()
    on, after, snippets = 0, 0, []
    for d, pos, s in find_dates(text, iso):
        if d < day:
            continue
        if d == day:
            on += 1
        else:
            after += 1
        if len(snippets) < 12:
            snippets.append({"date": d.isoformat(), "match": s,
                             "context": text[max(0, pos - snip):pos + len(s) + snip].replace("\n", " ")})
    return {"on_asof_day": on, "after_asof": after, "max_date": max((d.isoformat() for d, _, _ in
                                                                      find_dates(text, iso)), default=None),
            "snippets": snippets}


def outcome_hits(text: str, keywords: list[str], need: int = 2) -> list[str]:
    """Sentences holding an outcome word and at least ``need`` title keywords (or all, if fewer)."""
    need = min(need, len(keywords)) or 1
    hits = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):  # front pages are lists of lines: a line is a sentence
        low = sent.lower()
        if sum(k in low for k in keywords) >= need and any(re.search(r"\b" + re.escape(w) + r"\b", low)
                                                           for w in OUTCOME_WORDS):
            hits.append(sent[:300])
    return hits


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def gdelt_window(cutoff: dt.datetime, days: int = 30) -> tuple[str, str]:
    """Start ``days`` before as-of, end the second before it."""
    return ts14(cutoff - dt.timedelta(days=days)), ts14(cutoff - dt.timedelta(seconds=1))


def gdelt_seen(s: str) -> Optional[dt.datetime]:
    """GDELT ``seendate`` like ``20260207T153000Z``."""
    try:
        return dt.datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- network

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)
Getter = Callable[[str], tuple]


def decode_body(body: bytes, encoding: Optional[str]) -> bytes:
    """Undo gzip/deflate. Wayback ``id_`` replays the archived payload with its original Content-Encoding."""
    enc = (encoding or "").lower()
    if body[:2] == b"\x1f\x8b" or "gzip" in enc:
        return gzip.decompress(body)
    if "deflate" in enc:
        try:
            return zlib.decompress(body)
        except zlib.error:
            return zlib.decompress(body, -zlib.MAX_WBITS)
    return body


def http_get(url: str, timeout: int = 90) -> tuple[int, dict, bytes, float]:
    """(status, headers, decoded body, seconds). Never follows a redirect: a 3xx comes back with its Location."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*",
                                               "Accept-Encoding": "gzip, deflate"})
    t = time.time()
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            status, headers, body = r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        status, headers, body = e.code, dict(e.headers or {}), (e.read() if e.fp else b"")
    enc = headers.get("Content-Encoding") or headers.get("content-encoding")
    if enc or body[:2] == b"\x1f\x8b":
        headers["x-decoded-from"] = enc or "gzip-magic"
        body = decode_body(body, enc)
    return status, headers, body, time.time() - t


def polite_get(url: str, pause: float, tries: int = 5, get: Getter = http_get) -> tuple[int, dict, bytes, float, int]:
    """GET with a pause after each call and back-off on 429/5xx/network errors. Returns (..., attempts)."""
    wait = 30.0
    for attempt in range(1, tries + 1):
        try:
            status, headers, body, secs = get(url)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            status, headers, body, secs = -1, {"error": repr(e)}, b"", 0.0
        time.sleep(pause)
        if status == 429 or status >= 500 or status == -1:
            if attempt < tries:
                time.sleep(wait)
                wait *= 2
                continue
        return status, headers, body, secs, attempt
    return status, headers, body, secs, tries


def _save(name: str, body: bytes) -> str:
    p = OUT / "raw" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return str(p.relative_to(REPO))


def audit_wayback(task: dict, site: str, keywords: list[str], tag: str) -> dict:
    cutoff = cutoff_of(task["as_of"])
    rec = {"site": site, "cutoff": ts14(cutoff)}
    capture, n_window, cdx_secs = None, 0, 0.0
    for days in (3, 30):  # widen once if nothing in the last 3 days
        q = urllib.parse.urlencode({"url": site, "from": ts14(cutoff - dt.timedelta(days=days)),
                                    "to": ts14(cutoff - dt.timedelta(seconds=1)), "output": "json",
                                    "fl": "timestamp,original,statuscode,digest,length,mimetype"})
        status, _, body, secs, _ = polite_get("https://web.archive.org/cdx/search/cdx?" + q, WAYBACK_PAUSE)
        cdx_secs += secs
        if status != 200:
            rec["cdx_error"] = status
            break
        rows = json.loads(body or b"[]") if body.strip() else []
        rec["cdx_rows_at_or_after_cutoff"] = sum(parse_ts14(r[0]) >= cutoff for r in rows[1:])
        n_window = max(0, len(rows) - 1)
        capture = last_before(rows, cutoff)
        if capture:
            rec["cdx_window_days"] = days
            break
    rec.update({"cdx_captures_in_window": n_window, "cdx_secs": round(cdx_secs, 2)})
    if not capture:
        rec["capture"] = None
        return rec
    ts = capture["timestamp"]
    rec.update({"capture_ts": ts, "capture_original": capture["original"],
                "gap_hours": round((cutoff - parse_ts14(ts)).total_seconds() / 3600, 2),
                "cdx_digest": capture["digest"]})
    # Raw fetch at the exact timestamp, redirects refused.
    status, headers, body, secs, attempts = polite_get(raw_url(ts, capture["original"]), WAYBACK_PAUSE)
    rec.update({"raw_status": status, "raw_secs": round(secs, 2), "raw_attempts": attempts,
                "raw_encoding": headers.get("x-decoded-from")})
    try:
        check_raw_redirect(status, headers.get("Location") or headers.get("location"), ts)
    except RedirectRefused as e:
        rec["raw_refused"] = str(e)
        body = b""
    memento = headers.get("Memento-Datetime") or headers.get("memento-datetime")
    if memento:
        md = dt.datetime.strptime(memento, "%a, %d %b %Y %H:%M:%S GMT").replace(tzinfo=dt.timezone.utc)
        rec["memento_ts"] = ts14(md)
        rec["memento_matches"] = ts14(md) == ts
    if status == 200 and body:
        page = body.decode("utf-8", errors="replace")
        text = visible_text(page)
        rec.update({"raw_bytes": len(body), "raw_sha256": sha256(body), "text_chars": len(text),
                    "text_sha256": sha256(text.encode("utf-8")), "embedded_resources": count_embedded(page),
                    "raw_file": _save(f"{tag}_{re.sub(r'[^a-z]', '', site.lower())[:20]}_{ts}.html", body),
                    "text_dates": date_flags(text, cutoff, iso=False),
                    "html_iso_dates": date_flags(page, cutoff, iso=True, snip=40),
                    "outcome_hits": outcome_hits(text, keywords)})
        rec["wayback_rewrites_after"] = sum(parse_ts14(t) >= cutoff for t in RE_WB_TS.findall(page))
    # Careless variants: where would Wayback send us? (Location read, never followed.)
    for key, url in (("default", f"https://web.archive.org/web/{ts14(cutoff)}/{site}"),
                     ("id_at_asof", f"https://web.archive.org/web/{ts14(cutoff)}id_/{site}")):
        s, h, _, secs, _ = polite_get(url, WAYBACK_PAUSE)
        to = location_ts(h.get("Location") or h.get("location"))
        rec[f"{key}_status"] = s
        rec[f"{key}_redirect_ts"] = to
        rec[f"{key}_redirect_later"] = None if to is None else parse_ts14(to) >= cutoff
        rec[f"{key}_secs"] = round(secs, 2)
    return rec


def audit_gdelt(task: dict, keywords: list[str], tag: str) -> dict:
    cutoff = cutoff_of(task["as_of"])
    start, end = gdelt_window(cutoff)
    query = " ".join(keywords)
    q = urllib.parse.urlencode({"query": query, "mode": "artlist", "maxrecords": 75, "format": "json",
                                "startdatetime": start, "enddatetime": end, "sort": "datedesc"})
    # One try per task: from this PC the DOC API answered 429 to every request, even 10 s apart (12 Dec).
    status, _, body, secs, attempts = polite_get("https://api.gdeltproject.org/api/v2/doc/doc?" + q, GDELT_PAUSE,
                                                 tries=1)
    rec = {"query": query, "start": start, "end": end, "status": status, "secs": round(secs, 2),
           "attempts": attempts, "bytes": len(body), "body_sha256": sha256(body)}
    if body:
        rec["raw_file"] = _save(f"{tag}_gdelt.json", body)
    try:
        arts = json.loads(body).get("articles", []) if status == 200 and body.strip() else None
    except ValueError:
        arts = None
        rec["error_text"] = body[:200].decode("utf-8", errors="replace")
    if arts is None:
        rec["articles"] = None
        return rec
    seen = [gdelt_seen(a.get("seendate")) for a in arts]
    titles = "\n".join(a.get("title") or "" for a in arts)
    rec.update({"articles": len(arts), "domains": len({a.get("domain") for a in arts}),
                "latest_seen": max((ts14(s) for s in seen if s), default=None),
                "earliest_seen": min((ts14(s) for s in seen if s), default=None),
                "seen_at_or_after_cutoff": sum(1 for s in seen if s and s >= cutoff),
                "urls_sha256": sha256("\n".join(sorted(a.get("url") or "" for a in arts)).encode()),
                "title_dates": date_flags(titles, cutoff, iso=False),
                "title_outcome_hits": outcome_hits(titles, keywords)})
    return rec


GKG_OFFSETS_MIN = (15, 30, 45, 60, 360, 720, 1080, 1440)  # slot START = cutoff - offset; slot end <= cutoff


def gkg_slots(cutoff: dt.datetime, offsets: Iterable[int] = GKG_OFFSETS_MIN) -> list[str]:
    """GDELT 2.0 GKG 15-minute file stamps whose whole slot [stamp, stamp + 15 min) ends at or before as-of."""
    out = []
    for m in offsets:
        s = cutoff - dt.timedelta(minutes=m)
        s -= dt.timedelta(minutes=s.minute % 15, seconds=s.second)
        assert s + dt.timedelta(minutes=15) <= cutoff
        out.append(ts14(s))
    return out


RE_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)


def gkg_rows(text: str) -> list[dict]:
    """date, url, title and V2.1 enhanced dates (full day-resolution dates the article mentions)."""
    rows = []
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) < 27:
            continue
        dates, md = [], []
        for item in filter(None, f[16].split(";")):
            p = item.split("#")
            # GKG codebook: resolution 3 = day-level date with year, 4 = month and day without year (the common
            # case), 2 = month, 1 = year. gkg.jsonl (first pass) read 4 as full dates and found none; gkg_v2.jsonl
            # read only 3 (rare); gkg_v3.jsonl also counts 4, with the as-of year assumed.
            if len(p) < 4 or not all(x.isdigit() for x in p[1:4]):
                continue
            if p[0] == "3":
                d = _mk(int(p[3]), int(p[1]), int(p[2]))
                if d:
                    dates.append(d)
            elif p[0] == "4":
                md.append((int(p[1]), int(p[2])))
        m = RE_TITLE.search(f[26])
        rows.append({"date": f[1], "url": f[4], "title": html.unescape(m.group(1)) if m else "", "dates": dates,
                     "md": md})
    return rows


def mentions_after(row: dict, day: dt.date) -> bool:
    """A full date after the as-of day, or a year-less month-day after it in the as-of year."""
    return any(d > day for d in row["dates"]) or any(
        (x := _mk(day.year, m, d)) is not None and x > day for m, d in row.get("md", ()))


def keyword_match(row: dict, keywords: list[str], need: int = 2) -> bool:
    need = min(need, len(keywords)) or 1
    hay = (row["title"] + " " + row["url"]).lower()
    return sum(k in hay for k in keywords) >= need


def audit_gkg(task: dict, keywords: list[str], tag: str) -> dict:
    """GDELT 2.0 GKG static files (data.gdeltproject.org): the offline route when the DOC API is unavailable."""
    import io
    import zipfile
    cutoff = cutoff_of(task["as_of"])
    rec = {"slots": [], "rows": 0, "matched": 0, "date_field_at_or_after_cutoff": 0, "rows_mentioning_after": 0,
           "matched_mentioning_after": 0, "matched_outcome_hits": 0, "bytes": 0, "secs": 0.0, "missing": 0}
    matched_titles = []
    for stamp in gkg_slots(cutoff):
        saved = OUT / "raw" / f"{tag}_gkg_{stamp}.csv.zip"
        if saved.exists():  # re-parse an earlier download offline (same bytes; hash recorded again)
            status, body, secs = 200, saved.read_bytes(), 0.0
        else:
            # https: the http URL answers 301 to https, which the no-redirect client refuses (first v2 run).
            status, _, body, secs, _ = polite_get(f"https://data.gdeltproject.org/gdeltv2/{stamp}.gkg.csv.zip", 1.0,
                                                  tries=3)
        rec["secs"] += secs
        if status != 200:
            rec["missing"] += 1
            rec["slots"].append({"stamp": stamp, "status": status})
            continue
        if not saved.exists():
            _save(saved.name, body)
        text = zipfile.ZipFile(io.BytesIO(body)).read(f"{stamp}.gkg.csv").decode("utf-8", errors="replace")
        rows = gkg_rows(text)
        hit = [r for r in rows if keyword_match(r, keywords)]
        rec["slots"].append({"stamp": stamp, "status": 200, "bytes": len(body), "sha256": sha256(body),
                             "rows": len(rows), "matched": len(hit)})
        rec["bytes"] += len(body)
        rec["rows"] += len(rows)
        rec["matched"] += len(hit)
        rec["date_field_at_or_after_cutoff"] += sum(parse_ts14(r["date"]) >= cutoff for r in rows)
        rec["rows_mentioning_after"] += sum(mentions_after(r, cutoff.date()) for r in rows)
        rec["matched_mentioning_after"] += sum(mentions_after(r, cutoff.date()) for r in hit)
        matched_titles += [r["title"] for r in hit]
    rec["matched_outcome_hits"] = len(outcome_hits("\n".join(matched_titles), keywords))
    rec["matched_titles_sha256"] = sha256("\n".join(sorted(matched_titles)).encode())
    rec["matched_titles"] = matched_titles[:20]  # stays in runs/ (git-ignored)
    rec["secs"] = round(rec["secs"], 2)
    return rec


def run(dataset: Path = DATASET, out_name: str = "audit_full_v2.jsonl") -> Path:
    with open(dataset, encoding="utf-8") as f:
        tasks = sample_tasks(f)
    OUT.mkdir(parents=True, exist_ok=True)
    full = OUT / out_name  # audit_full.jsonl holds the first, gzip-undecoded attempt (kept, not used)
    done = set()
    if full.exists():  # resumable
        done = {json.loads(line)["task_id"] for line in full.read_text(encoding="utf-8").splitlines() if line}
    with open(OUT / "sample.json", "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=1)
    for i, task in enumerate(tasks):
        if task["task_id"] in done:
            continue
        tag = f"{i:02d}_{sha256(task['task_id'].encode())[:8]}"
        kw = title_keywords(task["title"])
        t0 = time.time()
        row = {**task, "i": i, "keywords": kw,
               "wayback": [audit_wayback(task, s, kw, tag) for s in FRONT_PAGES],
               "gdelt": audit_gdelt(task, kw, tag), "gkg": audit_gkg(task, kw, tag)}
        row["task_secs"] = round(time.time() - t0, 1)
        with open(full, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i + 1}/{len(tasks)}] {task['task_id']} {row['task_secs']}s", flush=True)
    return full


def rescan(src: str = "audit_full_v2.jsonl", dst: str = "audit_full_v3.jsonl") -> Path:
    """Offline: recompute the text scans from the saved raw captures (after the sentence-split fix). No network."""
    out = OUT / dst
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for line in (OUT / src).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            for w in r["wayback"]:
                if not w.get("raw_file"):
                    continue
                body = (REPO / w["raw_file"]).read_bytes()
                assert sha256(body) == w["raw_sha256"], w["raw_file"]
                page = body.decode("utf-8", errors="replace")
                text = visible_text(page)
                cutoff = cutoff_of(r["as_of"])
                w.update({"text_dates": date_flags(text, cutoff, iso=False),
                          "html_iso_dates": date_flags(page, cutoff, iso=True, snip=40),
                          "outcome_hits": outcome_hits(text, r["keywords"])})
            g = r["gdelt"]
            if g.get("articles"):
                arts = json.loads((REPO / g["raw_file"]).read_text(encoding="utf-8"))["articles"]
                titles = "\n".join(a.get("title") or "" for a in arts)
                cutoff = cutoff_of(r["as_of"])
                late = [s for s in (gdelt_seen(a.get("seendate")) for a in arts) if s and s >= cutoff]
                g.update({"title_dates": date_flags(titles, cutoff, iso=False),
                          "title_outcome_hits": outcome_hits(titles, r["keywords"]),
                          "max_hours_after_cutoff": round(max(((s - cutoff).total_seconds() / 3600 for s in late),
                                                              default=0.0), 2)})
            f.write(json.dumps(r) + "\n")
    return out


def run_gkg() -> Path:
    """GKG pass on its own (the v2 run used the http URL and got 301s). Resumable; writes gkg.jsonl."""
    tasks = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    path = OUT / "gkg_v3.jsonl"  # gkg.jsonl / gkg_v2.jsonl: earlier passes (date-resolution bugs); kept, not used
    done = set()
    if path.exists():
        done = {json.loads(line)["task_id"] for line in path.read_text(encoding="utf-8").splitlines() if line}
    for i, task in enumerate(tasks):
        if task["task_id"] in done:
            continue
        tag = f"{i:02d}_{sha256(task['task_id'].encode())[:8]}"
        rec = {"task_id": task["task_id"], "gkg": audit_gkg(task, title_keywords(task["title"]), tag)}
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[gkg {i + 1}/{len(tasks)}] {task['task_id']} matched {rec['gkg']['matched']}", flush=True)
    return path


def ccnews(months=("2025-08", "2026-02", "2026-08")) -> dict:
    """CC-NEWS index reachability: number of WARC files per month and one file's size (HEAD). No WARC download."""
    out = {}
    for m in months:
        y, mm = m.split("-")
        status, _, body, secs, attempts = polite_get(
            f"https://data.commoncrawl.org/crawl-data/CC-NEWS/{y}/{mm}/warc.paths.gz", 3.0)
        rec = {"status": status, "secs": round(secs, 2), "attempts": attempts}
        if status == 200:
            import gzip
            paths = gzip.decompress(body).decode().split()
            rec.update({"warc_files": len(paths), "first": paths[0], "last": paths[-1]})
            req = urllib.request.Request("https://data.commoncrawl.org/" + paths[0], method="HEAD",
                                         headers={"User-Agent": USER_AGENT})
            try:
                with _OPENER.open(req, timeout=60) as r:
                    rec["first_warc_bytes"] = int(r.headers.get("Content-Length") or 0)
            except Exception as e:  # noqa: BLE001
                rec["head_error"] = repr(e)[:200]
            time.sleep(3)
        out[m] = rec
    (OUT / "ccnews.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "ccnews.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- committed table (metadata + hashes only)

def _short(h: Optional[str]) -> str:
    return f"`{h[:12]}`" if h else "–"


def _yn(v) -> str:
    return "–" if v is None else ("**yes**" if v else "no")


def render(full: Path = OUT / "audit_full_v3.jsonl", date: str = "2026-12-11") -> Path:
    rows = [json.loads(line) for line in full.read_text(encoding="utf-8").splitlines() if line]
    rows.sort(key=lambda r: r["i"])
    gkg_path = full.parent / "gkg_v3.jsonl"
    if gkg_path.exists():  # the separate GKG pass replaces the v2 run's (301-refused) GKG fields
        gkg = {d["task_id"]: d["gkg"] for d in map(json.loads, gkg_path.read_text(encoding="utf-8").splitlines())}
        first = full.parent / "gkg.jsonl"  # download times: only the first (networked) GKG pass measured them
        secs = {d["task_id"]: d["gkg"]["secs"] for d in map(json.loads, first.read_text(encoding="utf-8").splitlines())
                } if first.exists() else {}
        for r in rows:
            r["gkg"] = gkg.get(r["task_id"], r.get("gkg"))
            if r["task_id"] in secs:
                r["gkg"]["secs"] = secs[r["task_id"]]
    L = [f"# News context leak audit, {date} (Prompt 56)", "",
         "Generated by `scripts/posthoc/news_audit.py render` from `runs/news_audit/audit_full.jsonl` (git-ignored). "
         "Metadata and hashes only: no article or page text is committed. Design and reading: "
         "[NEWS_CONTEXT_PROPOSAL.md](NEWS_CONTEXT_PROPOSAL.md).", "",
         f"Sample: {len(rows)} Kalshi TRAIN tasks from `priced-in-ddata/runs/distill_data/dataset.jsonl` "
         f"(seed {SEED}, `random.Random(0).sample` over task ids sorted), passed the D-54 guard. As-of = 00:00 UTC "
         "of the as-of date. Fields read: task id, event id, as-of, category, title. Front pages: "
         + ", ".join(f"`{s}`" for s in FRONT_PAGES) + ".", "",
         "## Tasks", "", "| # | task id | event | as-of | category | GDELT keywords (from title) |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['i']} | `{r['task_id']}` | `{r['event_id']}` | {r['as_of']} | {r['category']} | "
                 f"{' '.join(r['keywords'])} |")
    L += ["", "## (a) Wayback Machine, last capture strictly before as-of", "",
          "`gap h` = hours between capture and as-of. `default→later` / `id_@asof→later`: the careless URL at the "
          "as-of timestamp redirects to a capture at or after as-of (Location header read, not followed). "
          "`dates on/after` = month-name dates in the visible text on the as-of day / after it; `ISO on/after` = "
          "ISO dates anywhere in the raw HTML (scripts and metadata included) on / after the as-of day. On reading, "
          "every ISO flag is forward-scheduled page metadata (live-blog coverage end times, an events calendar, "
          "a script expiry constant, a pre-created market-wrap slug), not content from after the capture. "
          "`outcome hits` = lines with an outcome word and 2+ title keywords; all 7 are false positives on reading. "
          "`emb` = embedded resources (never fetched). `s` = all four requests for the page, including the two "
          "careless-URL checks.", "",
          "| # | site | capture (UTC) | gap h | raw | memento = ts | KB | text sha256 | emb | dates on/after | ISO on/after | "
          "outcome hits | default→later | id_@asof→later | s |",
          "|---|---|---|---:|---|---|---:|---|---:|---|---|---:|---|---|---:|"]
    for r in rows:
        for w in r["wayback"]:
            site = w["site"].split("//")[1].rstrip("/")
            if not w.get("capture_ts"):
                L.append(f"| {r['i']} | {site} | none ({w.get('cdx_error', 'no 200 capture in 30 d')}) | | | | | | | | "
                         "| | | | |")
                continue
            td, hd = w.get("text_dates") or {}, w.get("html_iso_dates") or {}
            secs = sum(w.get(k) or 0 for k in ("cdx_secs", "raw_secs", "default_secs", "id_at_asof_secs"))
            L.append(
                f"| {r['i']} | {site} | {w['capture_ts']} | {w['gap_hours']} | {w.get('raw_status')}"
                f"{' REFUSED' if w.get('raw_refused') else ''} | {_yn(w.get('memento_matches'))} | "
                f"{round((w.get('raw_bytes') or 0) / 1024)} | {_short(w.get('text_sha256'))} | "
                f"{w.get('embedded_resources', '–')} | {td.get('on_asof_day', '–')}/{td.get('after_asof', '–')} | "
                f"{hd.get('on_asof_day', '–')}/{hd.get('after_asof', '–')} | {len(w.get('outcome_hits') or [])} | "
                f"{_yn(w.get('default_redirect_later'))} | {_yn(w.get('id_at_asof_redirect_later'))} | {secs:.1f} |")
    L += ["", "## (b) GDELT DOC 2.0 API, title keywords, window [as-of − 30 d, as-of − 1 s]", "",
          "`seen ≥ as-of` counts articles the API returned although their `seendate` is at or after as-of (the "
          "request's `enddatetime` was as-of − 1 s); `max h late` = the latest of them, in hours after as-of.", "",
          "| # | status | articles | domains | latest seen (UTC) | seen ≥ as-of | max h late | title dates on/after | "
          "outcome hits | urls sha256 | s |", "|---|---|---:|---:|---|---:|---:|---|---:|---|---:|"]
    for r in rows:
        g = r["gdelt"]
        td = g.get("title_dates") or {}
        err = f" ({g['error_text'][:60].strip()})" if g.get("error_text") else ""
        L.append(f"| {r['i']} | {g['status']}{err} | {g.get('articles') if g.get('articles') is not None else '–'} | "
                 f"{g.get('domains', '–')} | {g.get('latest_seen') or '–'} | {g.get('seen_at_or_after_cutoff', '–')} | "
                 f"{g.get('max_hours_after_cutoff', '–')} | "
                 f"{td.get('on_asof_day', '–')}/{td.get('after_asof', '–')} | "
                 f"{len(g.get('title_outcome_hits') or [])} | {_short(g.get('urls_sha256'))} | {g['secs']} |")
    L += ["", "## (b2) GDELT 2.0 GKG static files, 8 slots per task ending at or before as-of", "",
          f"Slots start {', '.join(str(m) for m in GKG_OFFSETS_MIN)} minutes before as-of (15-minute files; each "
          "slot ends at or before as-of). `matched` = rows whose page title or URL holds at least 2 title keywords "
          "(all, if the title gives fewer). `mention > as-of` = rows whose GDELT-extracted dates include a date "
          "after the as-of day (year-less month-day dates taken in the as-of year): forward references such as "
          "schedules, not leaks by themselves, since every row was seen before as-of. `s` = download time of the "
          "first networked pass (later passes re-parsed the saved files).", "",
          "| # | slots OK | rows | DATE ≥ as-of | rows mention > as-of | matched | matched mention > as-of | "
          "matched outcome hits | MB | matched titles sha256 | s |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        k = r.get("gkg") or {}
        ok = sum(s.get("status") == 200 for s in k.get("slots", []))
        L.append(f"| {r['i']} | {ok}/{len(k.get('slots', []))} | {k.get('rows', '–')} | "
                 f"{k.get('date_field_at_or_after_cutoff', '–')} | {k.get('rows_mentioning_after', '–')} | "
                 f"{k.get('matched', '–')} | {k.get('matched_mentioning_after', '–')} | "
                 f"{k.get('matched_outcome_hits', '–')} | {round((k.get('bytes') or 0) / 1e6, 1)} | "
                 f"{_short(k.get('matched_titles_sha256'))} | {k.get('secs', '–')} |")
    cc = full.parent / "ccnews.json"
    if cc.exists():
        L += ["", "## (c) Common Crawl CC-NEWS index (no WARC downloaded)", "",
              "| month | status | WARC files | first WARC bytes (HEAD) |", "|---|---|---:|---:|"]
        for m, d in json.loads(cc.read_text(encoding="utf-8")).items():
            L.append(f"| {m} | {d['status']} | {d.get('warc_files', '–')} | {d.get('first_warc_bytes', '–')} |")
    path = REPO / "docs" / "build" / f"NEWS_AUDIT_{date}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "gkg", "rescan", "ccnews", "render", "sample"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        print(run())
    elif a.cmd == "rescan":
        print(rescan())
    elif a.cmd == "gkg":
        print(run_gkg())
    elif a.cmd == "ccnews":
        ccnews()
    elif a.cmd == "render":
        print(render())
    else:
        with open(DATASET, encoding="utf-8") as f:
            for t in sample_tasks(f):
                print(t["task_id"], t["as_of"], "|", t["title"])


if __name__ == "__main__":
    main()
