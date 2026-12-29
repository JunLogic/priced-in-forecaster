"""Constants and helpers shared by the G3 stage-2 code. Every number here is quoted from the frozen text
(docs/build/G3_PREREG_DRAFT.md §3, §4.3, §5, §6.1) and checked against it by tests/test_g3_guards.py."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ...data.models import from_ts
from ..splits import is_sports
from ..tasks import TaskBuilder
from ..world import DAY, World

REPO = Path(__file__).resolve().parents[4]

# --- seeds and builder parameters (§4.3) -----------------------------------------------------------------------
SPLIT_SEED = 404
BUILDER_SEED = 4040  # 10 x split seed, as in scripts/train_v1/build_tasks.py
HORIZON, MIN_HISTORY, MARGIN, BAND, HIDE = 7.0, 0, 3.0, (0.03, 0.97), 0.25
STRATA = ("ladder", "siblings", "isolated", "hidden-event")  # fixed order of the draw (stage-2 detail, see builder)
Q_MAX = 800  # per stratum, so N = 3,200 at most
MIN_N, MIN_EVENTS = 800, 100  # §4.2: run H1 only if N >= 800 and E >= 100
CONTEXT_K = 20  # §3: build_context(k = 20)
NEW_EVENT_FROM = "2026-12-08"  # §6.2: new event = first price on or after this date

# --- hashes recorded in the frozen text ------------------------------------------------------------------------
PM_DB_SHA256 = "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5".lower()
V12_COMMIT = "d20cf8a33ce44d8054dfcf5e9d55d4e84111d957"
V12_FILES = ("src/implied/forecaster/shrinkage.py", "src/implied/forecaster/policies.py")
STAGE1_COMMIT = "8c3cb7d2bf4f1fa50c41d4f91fbfe301d5c5fc1c"
STAGE1_FILE_SHA256 = "be82d4d0c2a66027e495ad8b982f35f34125b51960d58958f54f9a5e8d78a3a5"
AMENDMENT1_COMMIT = "7acd4496108c6d5aa5b4e32cf8285f1f2c8262c5"
AMENDMENT1_FILE_SHA256 = "f91f0062cd77c260def588869fcdefdfb77b40bf04e614d5efaa7cdf46268e79"
INGEST_BLOBS = {  # git blobs at the stage-1 commit (§5.1, A1.8)
    "src/implied/data/ingest.py": "d1f14d3365c7e87e0d50fbca6ca3473b0227c169",
    "src/implied/data/sources/polymarket.py": "a342d964a4db7e6c3b030305665838e871fc0d0d"}
PREREG = "docs/build/G3_PREREG_DRAFT.md"
TEST_LOG = "eval/TEST_LOG.md"
BRANCH = "g3-prereg"

# --- slice rule (§6.1), applied to the TARGET market of each task ----------------------------------------------
CRYPTO = frozenset({"airdrops", "bitcoin", "crypto", "crypto culture", "crypto legal", "crypto prices", "dogecoin",
                    "ethereum", "fdv", "hyperliquid", "lighter", "memecoins", "pre-market", "price milestone", "solana",
                    "stablecoins", "token launch", "xrp"})
CULTURE = frozenset({"awards", "box office", "celebrities", "culture", "entertainment", "movies", "music", "pop culture",
                     "the odyssey", "tv"})
# Title audit (a CHECK only; §4.0): same pattern as scripts/shrinkage/nonsports_check.py at cfe2b15.
SPORTS_TITLE = re.compile(
    r"\b(nba|nfl|mlb|nhl|mls|wnba|ufc|mma|nascar|f1|formula 1|grand prix|premier league|champions league|europa league|"
    r"la liga|serie a|bundesliga|ligue 1|world cup|super bowl|world series|stanley cup|fifa|uefa|ncaa|march madness|"
    r"wimbledon|us open|french open|australian open|olympics?|ballon d'or|heisman|mvp|playoffs?|"
    r"championship|tournament|golf|tennis|boxing|cricket|esports?|dota|counter-strike|league of legends|"
    r"rookie of the year|cy young|vs\.?)\b", re.I)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tags_of(m) -> set:
    return {str(t).lower() for t in (m.raw or {}).get("tags", [])} | {(m.category or "").lower()}


def slice_flags(m) -> dict:
    """§6.1: crypto / culture flags are independent; everything else = neither; without crypto = not crypto."""
    tg = tags_of(m)
    c, u = bool(tg & CRYPTO), bool(tg & CULTURE)
    return {"crypto": c, "culture": u, "rest": not c and not u, "without_crypto": not c}


def audit_sports(m) -> bool:
    """Title audit: registered rule OR a title match. Never changes the task set."""
    return is_sports(m) or bool(SPORTS_TITLE.search(m.title or ""))


def event_key(m) -> str:
    """Cluster key: the event (``m.series``), else the market id (as ``build_tasks.py`` and ``gates``)."""
    return m.series or m.id


def day_str(t: int) -> str:
    return from_ts(t)[:10]


@dataclass(frozen=True)
class EligibleDay:
    market_id: str
    t: int  # as-of, UTC midnight
    event: str
    p_now: float
    truth: float
    stratum: str  # pre-hiding stratum: isolated | siblings | ladder
    sibs: tuple
    meta: tuple  # sorted ((key, value), ...) from TaskBuilder._classify

    def meta_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.meta}


def enumerate_eligible(world: World, markets, start_ts: int, end_ts: int, classify: bool = True) -> list:
    """Every masked market-day the registered D-32 builder could draw in [start, end] (``TaskBuilder.build`` with
    horizon 7, min history 0, margin 3, band [0.03, 0.97], whole days), in a fixed order (market id, day).

    Same rules as ``TaskBuilder.build``: lo/hi from the market's first price, last price, close time and the window;
    the price at as-of in the band; a price at as-of + 7 d at most 2 days old. Both rules look past as-of (§4.3).
    The pre-hiding stratum uses only as-of reads (``TaskBuilder._classify``); no random number is drawn here."""
    tb = TaskBuilder(world, seed=0)
    cache, out = world.cache, []
    for m in sorted(markets, key=lambda x: x.id):
        if m.id not in cache.series:
            continue
        ts, _ = cache.series[m.id]
        lo = max(int(ts[0] + MIN_HISTORY * DAY), start_ts)
        hi = min(int(min(ts[-1], m.close_time or ts[-1]) - (HORIZON + MARGIN) * DAY), end_ts - int(HORIZON * DAY))
        first_day, last_day = (lo + DAY - 1) // DAY, hi // DAY
        for d in range(first_day, last_day + 1):
            t = d * DAY
            p = cache.at(m.id, t)
            if p is None or not (BAND[0] <= p <= BAND[1]):
                continue
            pt = cache.at(m.id, int(t + HORIZON * DAY), max_age=2 * DAY)
            if pt is None:
                continue
            if classify:
                stratum, sibs, meta = tb._classify(m.id, t)
            else:
                stratum, sibs, meta = "unclassified", [], {}
            meta = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in meta.items()))
            out.append(EligibleDay(m.id, t, event_key(m), float(p), float(pt), stratum, tuple(sibs), meta))
    return out


def count_by_stratum(days) -> dict:
    """{"all"|stratum: {"market_days": n, "events": e}} like ``g3_supply.eligible_by_stratum``."""
    n, ev = defaultdict(int), defaultdict(set)
    for d in days:
        for key in ("all", d.stratum):
            n[key] += 1
            ev[key].add(d.event)
    return {k: {"market_days": n[k], "events": len(ev[k])} for k in sorted(n)}


def slice_counts(tasks, markets_by_id: dict) -> dict:
    """Sizes of the §6.1 slices (tasks, events, shares) and the number of tasks flagged both crypto and culture."""
    flags = [slice_flags(markets_by_id[t.target_id]) for t in tasks]
    ev = [t.meta.get("event") or t.target_id for t in tasks]
    n, e_all = len(tasks), len(set(ev))
    out = {}
    for name in ("crypto", "culture", "rest", "without_crypto"):
        idx = [i for i, f in enumerate(flags) if f[name]]
        events = {ev[i] for i in idx}
        out[name] = {"tasks": len(idx), "events": len(events),
                     "share_tasks": len(idx) / n if n else None, "share_events": len(events) / e_all if e_all else None}
    out["overlap_crypto_and_culture_tasks"] = sum(f["crypto"] and f["culture"] for f in flags)
    return out
