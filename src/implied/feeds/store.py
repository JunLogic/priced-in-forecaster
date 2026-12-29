"""``feeds.db``: dated reference values, and the only ways to read them as of a time.

Two conditions apply to every read at time ``t`` (``docs/build/F1_SCOPE.md`` section 6): the row's
``available_at_utc`` is at or before ``t``, **and** its observation date is strictly before the UTC date of ``t``.

:class:`FeedStore` is the builder's side and accepts any ``t``. Policy-side code gets a :class:`FeedView`, which
follows :class:`implied.forecaster.world.View`: it holds an ``as_of`` and raises
:class:`~implied.forecaster.world.LeakError` for any later time. Never hand a policy the store.

The December 2026 window is sealed: no row with ``available_at_utc >= SEAL`` can be written.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import astuple, dataclass, fields
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

from ..forecaster.world import LeakError

__all__ = ["SEAL", "SealError", "FeedRow", "FeedStore", "FeedView", "iso_utc", "epoch"]

SEAL = "2026-12-01T00:00:00Z"
_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class SealError(ValueError):
    """Raised when a row from the sealed window is about to be stored."""


def iso_utc(t: float | datetime) -> str:
    """Fixed-width UTC text, so that string order is time order."""
    if not isinstance(t, datetime):
        t = datetime.fromtimestamp(int(math.floor(t)), timezone.utc)
    if t.tzinfo is None:
        raise ValueError("naive datetime")
    return t.astimezone(timezone.utc).strftime(_FORMAT)


def epoch(text: str) -> int:
    return int(datetime.strptime(text, _FORMAT).replace(tzinfo=timezone.utc).timestamp())


@dataclass(frozen=True)
class FeedRow:
    series_id: str
    source: str
    url: str
    obs_date: str
    value: float
    unit: str
    available_at_utc: str
    vintage: Optional[str]
    fetched_at_utc: str
    raw_file_sha256: str


_COLUMNS = ", ".join(f.name for f in fields(FeedRow))
_SCHEMA = f"""
CREATE TABLE feed_values (
    series_id TEXT NOT NULL,
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    obs_date TEXT NOT NULL CHECK (obs_date GLOB '????-??-??'),
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    available_at_utc TEXT NOT NULL
        CHECK (available_at_utc GLOB '????-??-??T??:??:??Z' AND available_at_utc < '{SEAL}'),
    vintage TEXT,
    fetched_at_utc TEXT NOT NULL,
    raw_file_sha256 TEXT NOT NULL,
    PRIMARY KEY (series_id, obs_date, available_at_utc)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class FeedStore:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    @classmethod
    def create(cls, path: str | Path, meta: Optional[dict] = None) -> "FeedStore":
        """A new, empty feeds database. Refuses to touch an existing file."""
        if str(path) != ":memory:" and Path(path).exists():
            raise FileExistsError(path)
        conn = sqlite3.connect(str(path))
        conn.executescript(_SCHEMA)
        conn.executemany("INSERT INTO meta VALUES (?, ?)", sorted({"seal": SEAL, **(meta or {})}.items()))
        conn.commit()
        return cls(conn)

    @classmethod
    def open(cls, path: str | Path) -> "FeedStore":
        """Read-only."""
        if not Path(path).exists():
            raise FileNotFoundError(path)
        return cls(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True))

    def close(self) -> None:
        self.conn.close()

    def add(self, rows: Iterable[FeedRow]) -> int:
        rows = list(rows)
        for r in rows:
            if r.available_at_utc >= SEAL:
                raise SealError(f"{r.series_id} {r.obs_date}: available_at {r.available_at_utc} is sealed")
            epoch(r.available_at_utc)
            date.fromisoformat(r.obs_date)
            if not math.isfinite(r.value):
                raise ValueError(f"{r.series_id} {r.obs_date}: value {r.value}")
        marks = ", ".join("?" * len(fields(FeedRow)))
        with self.conn:
            self.conn.executemany(f"INSERT INTO feed_values ({_COLUMNS}) VALUES ({marks})", [astuple(r) for r in rows])
        return len(rows)

    def series(self) -> list[str]:
        return [s for (s,) in self.conn.execute("SELECT DISTINCT series_id FROM feed_values ORDER BY series_id")]

    def as_of(self, series_id: str, t: int) -> Optional[FeedRow]:
        """The latest value readable at ``t``: newest observation date, then its newest version published by ``t``."""
        now = iso_utc(t)
        row = self.conn.execute(
            f"SELECT {_COLUMNS} FROM feed_values WHERE series_id = ? AND available_at_utc <= ? AND obs_date < ? "
            "ORDER BY obs_date DESC, available_at_utc DESC LIMIT 1", (series_id, now, now[:10])).fetchone()
        return FeedRow(*row) if row else None

    def history_as_of(self, series_id: str, t: int, since: Optional[str] = None) -> list[FeedRow]:
        """One row per observation date (from ``since``), each in its newest version published by ``t``."""
        now = iso_utc(t)
        found: dict[str, FeedRow] = {}
        for row in self.conn.execute(
                f"SELECT {_COLUMNS} FROM feed_values WHERE series_id = ? AND available_at_utc <= ? AND obs_date < ? "
                "AND obs_date >= ? ORDER BY obs_date, available_at_utc", (series_id, now, now[:10], since or "")):
            r = FeedRow(*row)
            found[r.obs_date] = r
        return list(found.values())


@dataclass
class FeedView:
    """What a plan may see of the feeds: values readable at times <= ``as_of``."""

    store: FeedStore
    as_of: int

    def _time(self, series_id: str, t: Optional[int]) -> int:
        t = self.as_of if t is None else int(t)
        if t > self.as_of:
            raise LeakError(f"asked for {series_id} at {t} > as_of {self.as_of}")
        return t

    def latest(self, series_id: str, t: Optional[int] = None) -> Optional[FeedRow]:
        return self.store.as_of(series_id, self._time(series_id, t))

    def history(self, series_id: str, days: int, t: Optional[int] = None) -> list[FeedRow]:
        """Observations dated within ``days`` calendar days before ``t``."""
        t = self._time(series_id, t)
        since = (datetime.fromtimestamp(t, timezone.utc).date() - timedelta(days=days)).isoformat()
        return self.store.history_as_of(series_id, t, since)

    def earlier(self, t: int) -> "FeedView":
        """A stricter view at an earlier time."""
        return FeedView(self.store, min(int(t), self.as_of))

    def age_days(self, row: FeedRow) -> int:
        """Calendar days from the row's observation date to the as-of date."""
        return (datetime.fromtimestamp(self.as_of, timezone.utc).date() - date.fromisoformat(row.obs_date)).days
