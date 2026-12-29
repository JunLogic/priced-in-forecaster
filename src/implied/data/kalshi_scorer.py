"""Scorer-only access to Kalshi settlement facts.

Everything here is known only after the fact. Evaluation code reads it *after* predictions are logged. A
:class:`implied.data.kalshi_world.KalshiWorld` holds no reference to this module or to the source file, and task,
context and policy code must not import it.

D-49: a settlement is returned only for a market that is final before 2026-12-01 00:00Z. For every other market the
settlement fields are None.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

from .models import to_ts

__all__ = ["KalshiScorer", "SettlementRecord"]

_SEAL_TS = to_ts("2026-12-01")


@dataclass(frozen=True)
class SettlementRecord:
    market_id: str
    sealed: bool  # not final before the seal: every settlement field below is None
    close_time: Optional[int]  # as last written by Kalshi: the actual close after an early close (D-52)
    expected_expiration_time: Optional[int]  # not checked for revisions
    outcome: Optional[int] = None  # 1 YES, 0 NO, None for sealed, scalar or void
    result: Optional[str] = None
    settlement_ts: Optional[int] = None
    settlement_value: Optional[float] = None
    expiration_value: Optional[str] = None
    lifetime_volume: Optional[float] = None


class KalshiScorer:
    def __init__(self, db_path: Union[str, Path]):
        self.conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)

    def record(self, market_id: str) -> Optional[SettlementRecord]:
        """None for an unknown market and for one opened at or after the seal."""
        r = self.conn.execute(
            "SELECT m.sealed, m.open_time, m.close_time, m.volume, m.raw, s.result, s.outcome, s.settlement_ts, "
            "s.settlement_value, s.expiration_value FROM markets m LEFT JOIN kalshi_settlements s "
            "ON s.market_id = m.id WHERE m.id = ?", (market_id,)).fetchone()
        if r is None:
            return None
        sealed, opened, close, volume, raw, result, outcome, settled, value, expiration = r
        if opened is None or opened >= _SEAL_TS:
            return None
        expected = to_ts(json.loads(raw or "{}").get("expected_expiration_time"))
        if sealed or settled is None or settled >= _SEAL_TS:
            return SettlementRecord(market_id, True, close, expected)
        return SettlementRecord(market_id, False, close, expected, outcome, result, settled, value, expiration, volume)

    def records(self, market_ids: Iterable[str]) -> dict[str, SettlementRecord]:
        found = ((i, self.record(i)) for i in market_ids)
        return {i: r for i, r in found if r is not None}

    def outcome(self, market_id: str) -> Optional[int]:
        r = self.record(market_id)
        return None if r is None else r.outcome

    def close(self) -> None:
        self.conn.close()
