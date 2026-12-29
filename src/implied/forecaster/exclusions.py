"""The training guard of D-54 and D-56: events that no training build may use, on either venue.

``eval/signal_confirm/excluded_from_training.json`` lists the Kalshi confirmation cohort, its Polymarket twins and
its situation clusters (``docs/build/KALSHI_COHORT.md``). Every training-set builder, trainer, reward and
train-split fit calls one of the ``check_*`` functions below, which raise :class:`ExcludedEventError` if a listed
event appears: as a target, as a hidden market, as a candidate in a context, or as a market id anywhere in a
training row. A missing or unreadable list raises too.

Nothing is dropped silently. To build a training set, leave the listed events out on purpose first:
``TaskBuilder(...).build(market_filter=allowed_market)`` on :func:`training_world`.

Code that builds tasks only to evaluate or measure says so explicitly (``allow_excluded=True``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Union

__all__ = ["EXCLUSION_FILE", "ExcludedEventError", "Exclusions", "load_exclusions", "check_events", "check_ids",
           "check_markets", "check_tasks", "check_context", "check_rows", "allowed_market", "training_world"]

EXCLUSION_FILE = Path(__file__).resolve().parents[3] / "eval" / "signal_confirm" / "excluded_from_training.json"
_MARKET_ID = re.compile(r"(?<![A-Za-z0-9])(?:polymarket|kalshi):[A-Za-z0-9._-]*[A-Za-z0-9]")


class ExcludedEventError(PermissionError):
    """Raised when a training build would use an event kept for evaluation. Never catch it and continue."""


@dataclass(frozen=True)
class Exclusions:
    kalshi_events: frozenset  # event tickers
    polymarket_events: frozenset  # event slugs (``Market.series``)
    market_ids: frozenset

    def has_event(self, event: Optional[str]) -> bool:
        return event in self.kalshi_events or event in self.polymarket_events

    def has_id(self, market_id: str) -> bool:
        """A listed market id, or a Kalshi ticker of a listed event (``<event>`` or ``<series>-<date>-...``)."""
        if market_id in self.market_ids:
            return True
        venue, _, ticker = market_id.partition(":")
        if venue != "kalshi":
            return False
        parts = ticker.split("-")  # a one-part prefix would be a whole series, so prefixes start at two
        return ticker in self.kalshi_events or any(
            "-".join(parts[:n]) in self.kalshi_events for n in range(2, len(parts)))

    def has_market(self, market) -> bool:
        return self.has_event(market.series) or self.has_id(market.id)


@lru_cache(maxsize=8)
def _read(path: str, stamp: tuple) -> Exclusions:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    kalshi, polymarket = d["kalshi_events"], d["polymarket_events"]
    return Exclusions(frozenset(kalshi), frozenset(polymarket),
                      frozenset(i for part in (kalshi, polymarket) for e in part.values() for i in e["market_ids"]))


def load_exclusions(path: Union[str, Path, None] = None) -> Exclusions:
    p = Path(path) if path is not None else EXCLUSION_FILE
    try:
        s = p.stat()
        return _read(str(p), (s.st_mtime_ns, s.st_size))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ExcludedEventError(f"the training exclusion list {p} cannot be read ({e!r}): no training build "
                                 "runs without it (D-54)") from e


def _refuse(found: Iterable[str], where: str) -> None:
    found = sorted(set(found))
    if found:
        raise ExcludedEventError(f"{where}: {len(found)} item(s) kept for evaluation by D-54/D-56, for example "
                                 f"{', '.join(found[:3])}. Training builds must leave them out.")


def check_events(events: Iterable[Optional[str]], where: str) -> None:
    x = load_exclusions()
    _refuse((e for e in events if x.has_event(e)), where)


def check_ids(market_ids: Iterable[str], where: str) -> None:
    x = load_exclusions()
    _refuse((i for i in market_ids if x.has_id(i)), where)


def check_markets(markets: Iterable, where: str) -> None:
    x = load_exclusions()
    _refuse((m.id for m in markets if x.has_market(m)), where)


def check_tasks(tasks: Iterable, where: str, world=None) -> None:
    """Targets and hidden markets of each task, its recorded event and, given the world, the markets' events."""
    x = load_exclusions()
    found = []
    for t in tasks:
        ids = [t.target_id, *t.hidden, *t.meta.get("ladder_siblings", ())]
        found += [i for i in ids if x.has_id(i)]
        if x.has_event(t.meta.get("event")):
            found.append(t.meta["event"])
        if world is not None:
            found += [i for i in ids if i in world.markets and x.has_market(world.markets[i])]
    _refuse(found, where)


def check_context(world, context, where: str) -> None:
    """Every candidate a training prompt would show."""
    x = load_exclusions()
    _refuse((c.market_id for c in context.candidates if x.has_market(world.markets[c.market_id])), where)


def _row_names(row: dict) -> tuple[list, list]:
    """Market ids and events a row records as fields: its ``event``, the target in ``task_id``
    (``mode:market:date:h``) and the task carried by a GRPO row."""
    ids, events = [], [row.get("event")]
    parts = str(row.get("task_id") or "").split(":")
    if len(parts) >= 4:
        ids.append(":".join(parts[1:-2]))
    if isinstance(row.get("task"), str):
        task = json.loads(row["task"])
        meta = task.get("meta") or {}
        ids += [task.get("target_id", ""), *task.get("hidden", ()), *meta.get("ladder_siblings", ())]
        events.append(meta.get("event"))
    return ids, events


def check_rows(rows: Iterable, where: str) -> None:
    """Finished training rows (dicts, or JSON lines): every ``polymarket:`` or ``kalshi:`` id written anywhere in
    them, prompts included, and the markets and events they record as fields."""
    x = load_exclusions()
    found = []
    for row in rows:
        if isinstance(row, str):
            found += [i for i in _MARKET_ID.findall(row) if x.has_id(i)]
            continue
        ids, events = _row_names(row)
        ids += _MARKET_ID.findall(json.dumps(row, ensure_ascii=False))
        found += [i for i in ids if x.has_id(i)]
        found += [e for e in events if x.has_event(e)]
    _refuse(found, where)


def allowed_market(market) -> bool:
    """A ``market_filter`` for :meth:`TaskBuilder.build` that leaves the listed events out."""
    return not load_exclusions().has_market(market)


def training_world(world):
    """``world`` without the listed markets: they cannot be targets, siblings or candidates."""
    x = load_exclusions()
    return world.without(m.id for m in world.markets.values() if x.has_market(m))
