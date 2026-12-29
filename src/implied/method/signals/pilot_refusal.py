"""The base-rate refusal set of the pilot (D-85.3): the pilot's targets, their twins and their clusters.

The pilot targets are open markets, so they are not in the settled base-rate table, but their TWINS (earlier or
sibling events asking nearly the same thing) can be, and a settled twin would hand the agent the answer. The base-rate
service therefore loads this set inside :func:`implied.method.signals.base_rate.query` (not in a CLI wrapper, so every
caller gets it) and

* refuses a query whose ``--series`` names a pilot target, its event, a market ticker, a twin or a cluster member
  (error code ``pilot_target``);
* removes every pilot event that IS in the table from every class, exactly like the target's own event.

The set uses candidate packets from ``eval/method_v1/pilot`` and its ``live`` subfolder (tickers,
event tickers, ``twin_events``, the ``event:`` cluster links and the ``base_rate_refuse_events`` list), so it needs no
prices and no database. A folder without candidate files gives an empty set (nothing is refused).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Union

__all__ = ["PILOT_DIR", "PilotRefusal", "load_refusal", "names_from_candidates"]

PILOT_DIR = Path(__file__).resolve().parents[4] / "eval" / "method_v1" / "pilot"


def _norm(name: str) -> str:
    n = (name or "").strip().upper()
    for p in ("KALSHI:", "EVENT:"):
        n = n.removeprefix(p)
    return n


def names_from_candidates(doc: dict) -> set:
    """Every ticker / event id of one candidate file that must stay out of the base rates."""
    out = {_norm(e) for e in doc.get("base_rate_refuse_events", [])}
    for c in doc.get("candidates", []):
        for key in ("ticker", "event_ticker", "market_id"):
            if c.get(key):
                out.add(_norm(c[key]))
        out.update(_norm(e) for e in c.get("twin_events", []))
        # cluster links are "event:<id>" for events; "who:" / "race:" keys are not tickers
        out.update(_norm(x) for x in c.get("cluster_links", []) if str(x).lower().startswith("event:"))
    out.discard("")
    return out


@dataclass(frozen=True)
class PilotRefusal:
    names: frozenset = frozenset()
    files: tuple = ()

    def hits(self, given: Optional[str]) -> Optional[str]:
        """The refusal-set name that ``given`` is or belongs to (a market ticker is '<event>-<strike>'), else None."""
        up = _norm(given or "")
        if not up:
            return None
        if up in self.names:
            return up
        parts = up.split("-")
        for i in range(len(parts) - 1, 1, -1):
            if "-".join(parts[:i]) in self.names:
                return "-".join(parts[:i])
        return None

    def table_events(self, table) -> set:
        """Hashes of the pilot events that are rows of ``table`` (the rows to subtract from every class)."""
        rows = (table.find(n) for n in self.names)
        return {r[0] for r in rows if r is not None}


@lru_cache(maxsize=8)
def _load(path: str, stamp: tuple) -> PilotRefusal:
    names, files = set(), []
    for relative, _, _ in stamp:
        candidate = Path(path) / relative
        names |= names_from_candidates(json.loads(candidate.read_text(encoding='utf-8')))
        files.append(relative)
    return PilotRefusal(frozenset(names), tuple(files))


def load_refusal(cand_dir: Union[str, Path, None] = None) -> PilotRefusal:
    """The refusal set of the candidate files in ``cand_dir`` (default: the committed pilot folder), cached on the
    files' mtimes so a new pull is picked up at once."""
    d = Path(cand_dir) if cand_dir is not None else PILOT_DIR
    packets = sorted([*d.glob('pilot_pull_*.json'), *(d / 'live').glob('pilot_pull_*.json')])
    stamp = []
    for packet in packets:
        info = packet.stat()
        stamp.append((packet.relative_to(d).as_posix(), info.st_mtime_ns, info.st_size))
    return _load(str(d), tuple(stamp))
