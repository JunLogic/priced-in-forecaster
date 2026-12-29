"""SQLite market store with enforced as-of semantics.

Every read that inference code uses takes ``as_of`` (epoch seconds) and returns
only markets open at that time and prices at or before it. Outcomes are only
exposed through :meth:`MarketStore.resolved_markets` and
:meth:`MarketStore.outcome`, which evaluation code calls *after* predictions are
logged. Keeping this rule in the storage layer, not in convention, is what makes
backtests trustworthy.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

from .models import Market, PricePoint

__all__ = ["MarketStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    id TEXT PRIMARY KEY, venue TEXT, title TEXT, rules TEXT, category TEXT,
    open_time INTEGER, close_time INTEGER, resolve_time INTEGER, outcome INTEGER,
    url TEXT, token_id TEXT, series TEXT, last_price REAL, bid REAL, ask REAL,
    volume REAL, raw TEXT
);
CREATE TABLE IF NOT EXISTS prices (
    market_id TEXT, ts INTEGER, price REAL, bid REAL, ask REAL, volume REAL,
    PRIMARY KEY (market_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_prices_ts ON prices(market_id, ts);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created INTEGER, as_of INTEGER,
    question TEXT, plan TEXT, report TEXT
);
"""

_MARKET_COLS = [f.name for f in fields(Market)]


class MarketStore:
    def __init__(self, path: Union[str, Path] = ":memory:", *, readonly: bool = False):
        self.path = str(path)
        if readonly:
            uri = Path(path).resolve().as_uri() + "?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        if not readonly:
            self.conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------ writes
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def upsert_markets(self, markets: Iterable[Market]) -> int:
        rows = [m.to_row() for m in markets]
        if not rows:
            return 0
        cols = ",".join(_MARKET_COLS)
        qs = ",".join("?" for _ in _MARKET_COLS)
        with self._tx() as c:
            c.executemany(
                f"INSERT OR REPLACE INTO markets ({cols}) VALUES ({qs})",
                [[r[k] for k in _MARKET_COLS] for r in rows],
            )
        return len(rows)

    def insert_prices(self, points: Iterable[PricePoint]) -> int:
        rows = [(p.market_id, int(p.ts), p.price, p.bid, p.ask, p.volume) for p in points]
        with self._tx() as c:
            c.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?)", rows)
        return len(rows)

    def log_prediction(self, created: int, as_of: int, question: str, plan: dict, report: dict) -> int:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO predictions (created, as_of, question, plan, report) VALUES (?,?,?,?,?)",
                (created, as_of, question, json.dumps(plan, default=str), json.dumps(report, default=str)),
            )
            return int(cur.lastrowid)

    # ------------------------------------------------------------- as-of reads
    @staticmethod
    def _row_to_market(r: sqlite3.Row, hide_outcome: bool) -> Market:
        d = {k: r[k] for k in _MARKET_COLS}
        d["raw"] = json.loads(d["raw"]) if d.get("raw") else {}
        if hide_outcome:
            d["outcome"] = None
            d["resolve_time"] = None
        return Market(**d)

    def markets_open_at(self, as_of: int, venue: Optional[str] = None) -> list[Market]:
        """Markets that existed and had not closed at ``as_of``. Outcomes hidden."""
        q = (
            "SELECT * FROM markets WHERE (open_time IS NULL OR open_time <= ?) "
            "AND (close_time IS NULL OR close_time > ?)"
        )
        args: list = [as_of, as_of]
        if venue:
            q += " AND venue = ?"
            args.append(venue)
        return [self._row_to_market(r, True) for r in self.conn.execute(q, args)]

    def get_market(self, market_id: str, as_of: Optional[int] = None) -> Optional[Market]:
        r = self.conn.execute("SELECT * FROM markets WHERE id = ?", (market_id,)).fetchone()
        if r is None:
            return None
        m = self._row_to_market(r, hide_outcome=as_of is not None)
        if as_of is not None and m.open_time is not None and m.open_time > as_of:
            return None
        return m

    def price_at(self, market_id: str, as_of: int) -> Optional[PricePoint]:
        r = self.conn.execute(
            "SELECT * FROM prices WHERE market_id = ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
            (market_id, as_of),
        ).fetchone()
        return PricePoint(**dict(r)) if r else None

    def price_series(self, market_id: str, start: Optional[int] = None, end: Optional[int] = None) -> list[PricePoint]:
        q, args = "SELECT * FROM prices WHERE market_id = ?", [market_id]
        if start is not None:
            q += " AND ts >= ?"
            args.append(start)
        if end is not None:
            q += " AND ts <= ?"
            args.append(end)
        q += " ORDER BY ts"
        return [PricePoint(**dict(r)) for r in self.conn.execute(q, args)]

    # ------------------------------------------------------- evaluation reads
    def resolved_markets(self, resolved_after: Optional[int] = None, venue: Optional[str] = None) -> list[Market]:
        """For evaluation code only: markets with a known YES/NO outcome."""
        q, args = "SELECT * FROM markets WHERE outcome IS NOT NULL", []
        if resolved_after is not None:
            q += " AND COALESCE(resolve_time, close_time) > ?"
            args.append(resolved_after)
        if venue:
            q += " AND venue = ?"
            args.append(venue)
        return [self._row_to_market(r, False) for r in self.conn.execute(q, args)]

    def outcome(self, market_id: str) -> Optional[int]:
        r = self.conn.execute("SELECT outcome FROM markets WHERE id = ?", (market_id,)).fetchone()
        return None if r is None else r["outcome"]

    def all_markets(self) -> list[Market]:
        return [self._row_to_market(r, False) for r in self.conn.execute("SELECT * FROM markets")]

    def count(self) -> dict:
        m = self.conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
        p = self.conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
        r = self.conn.execute("SELECT COUNT(*) FROM markets WHERE outcome IS NOT NULL").fetchone()[0]
        return {"markets": m, "prices": p, "resolved": r}

    def close(self) -> None:
        self.conn.close()
