"""Sports filter for the bank: the series category, the repo's sports tag list, then a keyword fallback on the wording.

Method v0 excludes sports entirely (DESIGN_method_v0.md, leakage policy: sportsbooks quote the same events). The
reader already keeps only the D-48 core categories, which have no sports category; this filter is the second line,
for sports questions filed under another category ("Will the Chiefs win the Super Bowl?" under Politics, say).
It errs on the side of excluding.
"""

from __future__ import annotations

import re
from typing import Optional

from ...data.models import Market
from ...forecaster.splits import is_sports

__all__ = ["SPORTS_CATEGORIES", "SPORTS_KEYWORDS", "sports_reason", "is_sports_row"]

SPORTS_CATEGORIES = frozenset({"sports", "esports"})

# Whole words or phrases, matched case-insensitively on title, sub-titles, event title and the series ticker.
SPORTS_KEYWORDS = (
    "nfl", "nba", "wnba", "mlb", "nhl", "mls", "ncaa", "ncaaf", "ncaab", "ufc", "mma", "pga", "lpga", "atp", "wta",
    "fifa", "uefa", "f1", "formula 1", "formula one", "nascar", "indycar", "grand prix", "super bowl", "world series",
    "stanley cup", "nba finals", "march madness", "final four", "world cup", "champions league", "premier league",
    "la liga", "serie a", "bundesliga", "ligue 1", "wimbledon", "us open tennis", "french open", "australian open",
    "roland garros", "ryder cup", "the masters", "heisman", "olympics", "olympic games", "touchdown", "touchdowns",
    "quarterback", "home run", "home runs", "rushing yards", "passing yards", "goalscorer", "hat trick", "playoffs",
    "playoff", "mvp award", "cy young", "draft pick", "boxing", "heavyweight", "esports", "league of legends",
    "counter-strike", "counter strike", "dota", "valorant", "cricket", "rugby", "tennis", "golf", "baseball",
    "basketball", "football", "soccer", "hockey")
_KEYWORDS = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(k) for k in sorted(SPORTS_KEYWORDS, key=len,
                                                                                         reverse=True)) + r")(?![a-z0-9])")
# Series tickers of sports leagues ("KXNFLGAME", "KXNBA...", "KXMLB...").
_TICKER = re.compile(r"^KX(?:NFL|NBA|WNBA|MLB|NHL|MLS|NCAA|UFC|PGA|ATP|WTA|F1|NASCAR|EPL|UCL|FIFA|MMA|BOX|GOLF|TENNIS)")


def sports_reason(row: dict) -> Optional[str]:
    """Why a market row counts as sports (``category``, ``tag``, ``ticker`` or ``keyword:<word>``), else None."""
    cat = str(row.get("category") or "").lower()
    if cat in SPORTS_CATEGORIES:
        return "category"
    probe = Market(id="", venue="kalshi", title="", category=cat, raw={"tags": list(row.get("tags") or [])})
    if is_sports(probe):
        return "tag"
    if _TICKER.match(str(row.get("series_ticker") or "")):
        return "ticker"
    text = " ".join(str(row.get(k) or "") for k in ("title", "market_title", "yes_sub_title", "no_sub_title",
                                                    "event_title", "event_sub_title")).lower()
    m = _KEYWORDS.search(text)
    return f"keyword:{m.group(0)}" if m else None


def is_sports_row(row: dict) -> bool:
    return sports_reason(row) is not None
