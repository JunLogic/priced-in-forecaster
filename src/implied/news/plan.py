"""The download plan: which GKG 15-minute files, in which order. Pure function of ``config``.

For each as-of date on the grid we want the slots in the ``WINDOW_DAYS`` before it. Slot ``j`` counts back from the
as-of (j = 0 is the newest slot, whose stamp is as_of - 15 min). Only every ``STRIDE``-th slot is planned (hourly
files). The order is by the bit-reversal (van der Corput) rank of ``j``, then date, so that any prefix of the plan is
an even thinning of every window: stopping early leaves a uniform, thinner corpus, never a lopsided one.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta

from . import config as C

STAMP_FMT = "%Y%m%d%H%M%S"


def vdc(j: int, bits: int = 16) -> float:
    """Radical inverse of j in base 2: 0, .5, .25, .75, .125, ..."""
    r, f = 0.0, 0.5
    while j and bits:
        r += (j & 1) * f
        j >>= 1
        f /= 2
        bits -= 1
    return r


def asof_grid() -> list[datetime]:
    out, d = [], C.GRID_START
    while d <= C.GRID_END:
        out.append(d)
        d += timedelta(days=C.GRID_STEP_DAYS)
    return out


def stamp_of(dt: datetime) -> str:
    return dt.astimezone(C.UTC).strftime(STAMP_FMT)


def parse_stamp(s: str) -> datetime:
    return datetime.strptime(s[:14], STAMP_FMT).replace(tzinfo=C.UTC)


@dataclass(frozen=True)
class PlanItem:
    stamp: str
    url: str
    as_of: str  # ISO date of the first as-of that asked for this slot
    j: int
    rank: float

    @property
    def name(self) -> str:
        return f"{self.stamp}.gkg.csv.zip"


def build_plan() -> list[PlanItem]:
    seen: dict[str, PlanItem] = {}
    n_slots = C.WINDOW_DAYS * 96
    for as_of in asof_grid():
        for j in range(0, n_slots, C.STRIDE):
            stamp = stamp_of(as_of - (j + 1) * C.SLOT)
            if stamp in seen:
                continue
            seen[stamp] = PlanItem(stamp, C.GKG_URL.format(stamp=stamp), as_of.date().isoformat(), j, vdc(j))
    return sorted(seen.values(), key=lambda p: (p.rank, p.as_of, p.stamp))


def plan_text(plan: list[PlanItem]) -> str:
    return "".join(f"{p.stamp}\t{p.as_of}\t{p.j}\n" for p in plan)


def plan_hash(plan: list[PlanItem]) -> str:
    return hashlib.sha256(plan_text(plan).encode()).hexdigest()
