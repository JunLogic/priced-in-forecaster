"""A live Kalshi snapshot for the harness, and the View it is read through (Step B's "live World").

``take``: one public, read-only pull of every open in-scope event (``bank.kalshi_live.pull``: the live log's D-48 scope,
no sports, the D-49 price), raw bodies kept gzipped with their SHA-256, then ``rows.json.gz`` (one priced market per row)
and ``events.json.gz`` (every event's member list). The pull time is the snapshot's ``as_of``. Nothing after it exists.

``LiveView`` is the only way the harness reads a price. It is built with the denied tickers (the target and its twins,
unless ``--use-target-price``) and raises ``forecaster.world.LeakError`` on a read of one, the same rule as
``forecaster.world.View``. Listings (``priced_rows``) silently drop denied tickers.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from ...forecaster.world import LeakError

__all__ = ["DEFAULT_ROOT", "take", "load", "Snapshot", "LiveView", "latest"]

HARNESS_ROOT = Path(os.environ.get("IMPLIED_HARNESS_ROOT") or Path(__file__).resolve().parents[4] / "runs" / "harness")
DEFAULT_ROOT = HARNESS_ROOT / "snapshots"  # IMPLIED_HARNESS_ROOT lets two worktrees share one snapshot and bench


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def take(root=DEFAULT_ROOT, fetch=None, now: Optional[int] = None, say=print) -> Path:
    """Pull now and write ``<root>/<id>/``; returns the folder."""
    from ..bank.kalshi_live import GzipRawStore, pull
    now = int(now if now is not None else time.time())
    sid = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    store = GzipRawStore(root / sid, "raw")
    t0 = time.time()
    rows, events, funnel = pull(fetch=fetch, store=store, now=now, say=say)
    out = root / sid
    (out / "rows.json.gz").write_bytes(gzip.compress(json.dumps(rows).encode("utf-8"), mtime=0))
    (out / "events.json.gz").write_bytes(gzip.compress(json.dumps(events).encode("utf-8"), mtime=0))
    meta = {"snapshot_id": sid, "as_of": now, "as_of_utc": _iso(now), "n_rows": len(rows), "n_events": len(events),
            "funnel": funnel, "raw_manifest_sha256": store.manifest_sha256(), "seconds": round(time.time() - t0, 1)}
    (out / "raw" / "manifest.json").write_text(json.dumps(store.manifest, indent=1, sort_keys=True), encoding="utf-8")
    (out / "snapshot.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def latest(root=DEFAULT_ROOT) -> Optional[Path]:
    ds = sorted(p for p in Path(root).glob("*") if (p / "snapshot.json").exists()) if Path(root).is_dir() else []
    return ds[-1] if ds else None


class Snapshot:
    """The rows and events of one pull (``take``), or of a test fixture (``Snapshot(rows, events, as_of)``)."""

    def __init__(self, rows: list, events: dict, as_of: int, snapshot_id: str = "fixture", path: Optional[Path] = None):
        self.rows, self.events, self.as_of, self.snapshot_id, self.path = list(rows), dict(events), int(as_of), \
            snapshot_id, path
        self.news: Optional[dict] = None  # skill snapshots only: {"index": absolute path, "covered_until", "status", ...}
        self.by_ticker = {r["ticker"]: r for r in self.rows}
        self.by_event: dict = {}
        for r in self.rows:
            self.by_event.setdefault(r["event_ticker"], []).append(r)
        self.by_series: dict = {}
        for r in self.rows:
            self.by_series.setdefault(r["series_ticker"], []).append(r)

    @property
    def as_of_utc(self) -> str:
        return _iso(self.as_of)

    # ---- when was a price alive? Kalshi's ``updated_time`` does not say it: of the 10,270 markets whose quotes changed between the pulls of
    # 21 and 22 Dec 2026, 10,219 kept the same ``updated_time`` (it follows changes of the market's texts and settings).
    def _earlier(self) -> list:
        if self.path is None:
            return []
        if getattr(self, "_older", None) is None:
            here = Path(self.path)
            roots = (here.parent, here.parent.parent / "_old" / here.parent.name)
            ps = sorted((p for r in roots if r.is_dir() for p in r.iterdir() if p.name < here.name and (p / "rows.json.gz").is_file()), key=lambda p: p.name)
            self._older = []
            for p in reversed(ps[-4:]):
                meta = json.loads((p / "snapshot.json").read_text(encoding="utf-8"))
                self._older.append((int(meta["as_of"]), {r["ticker"]: r for r in json.loads(gzip.decompress((p / "rows.json.gz").read_bytes()))}))
        return self._older

    def alive_at(self, ticker: str) -> Optional[tuple]:
        """(time, "traded" | "quoted"): people were certainly active in this market AFTER that time, so its price can hold what was public
        by then. None: nothing shows it. ``volume_24h`` first, else the latest earlier pull with another quote or volume."""
        r = self.by_ticker[ticker]
        if float(r.get("volume_24h") or 0) > 0:
            return self.as_of - 86400, "traded"
        for at, rows in self._earlier():
            o = rows.get(ticker)
            if o is None:
                return None
            if any(o.get(k) != r.get(k) for k in ("bid", "ask", "volume")):
                return at, "quoted"
        return None

    def view(self, denied: Iterable[str] = ()) -> "LiveView":
        return LiveView(self, denied)


def load(path) -> Snapshot:
    p = Path(path)
    meta = json.loads((p / "snapshot.json").read_text(encoding="utf-8"))
    rows = json.loads(gzip.decompress((p / "rows.json.gz").read_bytes()))
    events = json.loads(gzip.decompress((p / "events.json.gz").read_bytes()))
    snap = Snapshot(rows, events, meta["as_of"], meta["snapshot_id"], p)
    nf = p / "news.json"  # written by the daily skill refresh (skill_data): the index path is relative to the skill_data root
    if nf.is_file():
        news = json.loads(nf.read_text(encoding="utf-8"))
        ix = (p.parent.parent / news["index"]).resolve()
        if ix.is_file():
            snap.news = {**news, "index": str(ix)}
    return snap


class LiveView:
    """Prices of one snapshot with some tickers denied. ``row(t)`` of a denied ticker raises ``LeakError``."""

    def __init__(self, snap: Snapshot, denied: Iterable[str] = ()):
        self.snap = snap
        self.denied = frozenset(denied)
        self.as_of = snap.as_of

    def row(self, ticker: str) -> Optional[dict]:
        if ticker in self.denied:
            raise LeakError(f"{ticker} is denied in this forecast (the target or one of its twins)")
        return self.snap.by_ticker.get(ticker)

    def priced_rows(self, rows: Iterable[dict]) -> list:
        return [r for r in rows if r["ticker"] not in self.denied]

    def event_rows(self, event_ticker: str) -> list:
        return self.priced_rows(self.snap.by_event.get(event_ticker, []))

    def series_rows(self, series_ticker: str) -> list:
        return self.priced_rows(self.snap.by_series.get(series_ticker, []))
