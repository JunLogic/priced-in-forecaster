"""Map a market to the underlying it needs, using the versioned mapping file.

The mapping (``mapping_v1.json``) holds the series registry and an ordered rule list; the first rule whose
conditions all match wins. Only listing-time text is read: venue, Kalshi series ticker, title and rules.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Optional

__all__ = ["MAPPING_PATH", "Underlying", "load_mapping", "classify"]

MAPPING_PATH = Path(__file__).with_name("mapping_v1.json")


@dataclass(frozen=True)
class Underlying:
    rule_id: str
    cls: str
    subtype: str
    series: tuple[str, ...] = ()
    ladder_series: Optional[str] = None  # series quoted in the same quantity as the thresholds
    ladder_scale: float = 1.0  # threshold units per series unit
    proxy: bool = False  # the series is not the source or definition the market resolves on
    reason: str = ""  # why there is no feed


@cache
def load_mapping(path: str = str(MAPPING_PATH)) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _underlying(rule: dict) -> Underlying:
    return Underlying(rule["id"], rule["class"], rule.get("subtype", ""), tuple(rule.get("series", ())),
                      rule.get("ladder"), float(rule.get("ladder_scale", 1.0)), bool(rule.get("proxy", False)),
                      rule.get("reason", ""))


def classify(venue: str, title: str, rules: str = "", series_ticker: Optional[str] = None,
             mapping: Optional[dict] = None) -> Underlying:
    mapping = mapping or load_mapping()
    # venues write non-breaking spaces inside phrases ("United\xa0States")
    title, rules = " ".join((title or "").split()), " ".join((rules or "").split())
    for rule in mapping["rules"]:
        if rule["venue"] != venue:
            continue
        if "series_ticker" in rule and not re.fullmatch(rule["series_ticker"], series_ticker or ""):
            continue
        if "title" in rule and not re.search(rule["title"], title, re.I):
            continue
        if "rules" in rule and not re.search(rule["rules"], rules, re.I):
            continue
        return _underlying(rule)
    return _underlying(mapping["default"])
