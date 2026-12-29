"""Canonical records shared by every venue adapter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

__all__ = ["Market", "PricePoint", "to_ts", "from_ts"]


def to_ts(value: Any) -> Optional[int]:
    """Parse ISO strings, datetimes, or epoch seconds/milliseconds into epoch seconds (UTC)."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    if isinstance(value, (int, float)):
        v = float(value)
        return int(v / 1000) if v > 1e11 else int(v)
    s = str(value).strip()
    if s.replace(".", "", 1).isdigit():
        return to_ts(float(s))
    s = s.replace("Z", "+00:00")
    if len(s) == 10:  # YYYY-MM-DD
        s += "T00:00:00+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def from_ts(ts: Optional[int]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class Market:
    """A binary (YES/NO) contract, normalised across venues.

    ``outcome`` is 1 (YES), 0 (NO) or None (unresolved / scalar / void).
    Inference code must never read ``outcome``: the store hides it from as-of queries.
    """

    id: str
    venue: str
    title: str
    rules: str = ""
    category: str = ""
    open_time: Optional[int] = None
    close_time: Optional[int] = None
    resolve_time: Optional[int] = None
    outcome: Optional[int] = None
    url: str = ""
    token_id: str = ""  # venue-specific id needed to fetch prices (e.g. Polymarket CLOB token)
    series: str = ""  # venue-specific grouping (Kalshi series / Polymarket event)
    last_price: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    volume: Optional[float] = None
    raw: dict = field(default_factory=dict)

    def text(self) -> str:
        return f"{self.title}. {self.rules}".strip()

    def to_row(self) -> dict:
        d = asdict(self)
        d["raw"] = json.dumps(self.raw, default=str)[:20000]
        return d


@dataclass
class PricePoint:
    market_id: str
    ts: int
    price: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    volume: Optional[float] = None

    def mid(self) -> Optional[float]:
        if self.bid is not None and self.ask is not None and self.ask >= self.bid:
            return 0.5 * (self.bid + self.ask)
        return self.price
