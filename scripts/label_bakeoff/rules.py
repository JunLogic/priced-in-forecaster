"""Rules-alone contestant: the repo's existing structure detection, applied to text and event metadata only.

It reuses ``forecaster.ladder`` (title keys) and the relations of ``scripts/feasibility/labeller_quality.py``
(``norm_title``, ``ladder_relation``). It can only ever say EQUIVALENT or BOUND:

* same normalised title in the same event -> EQUIVALENT;
* date or threshold ladder in the same event (``ladder_axis``) -> BOUND;
* same event, both ``negRisk``, exactly two markets listed -> EQUIVALENT (complement);
* same event, both ``negRisk``, more markets -> BOUND (mutually exclusive field; the code cannot tell whether the
  field is exhaustive);
* anything else -> no label. It can never say CLUE or UNRELATED, and it never finds a cross-event relation.

The cross-event variant (``cross_event=True``) also applies the ladder rule between events whose title templates
match; it is reported separately because the template drops months, so different periods can collide.

Market close times are not used (venue close times in the snapshot can reflect resolution).

Kalshi targets take the rules of :mod:`implied.forecaster.kalshi_structure` instead (strike terms,
``mutually_exclusive``, ladders within an event and within a series; ``cross_event`` changes nothing there).
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from implied.forecaster import kalshi_structure
from implied.forecaster.ladder import parse_key

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "feasibility"))
from labeller_quality import ladder_relation, norm_title  # noqa: E402


def listed(world, series: str, t: int) -> list[str]:
    """Markets of an event with a first price at or before ``t``."""
    return [m for m in world.index.by_series.get(series, []) if world.cache.first_ts(m) <= t]


def label(world, target_id: str, cand_id: str, as_of: int, cross_event: bool = False) -> tuple[Optional[str], str]:
    t, c = world.markets[target_id], world.markets[cand_id]
    if getattr(t, "venue", None) == "kalshi":
        return kalshi_structure.label(world, target_id, cand_id, as_of)
    same_event = bool(t.series) and t.series == c.series
    if same_event and norm_title(t.title) == norm_title(c.title):
        return "EQUIVALENT", "same-title"
    if same_event or cross_event:
        kc = parse_key(c.title, None, world.cache.first_ts(cand_id))
        kt = parse_key(t.title, None, world.cache.first_ts(target_id))
        rel = ladder_relation(kc, kt)
        if rel:
            return "BOUND", f"ladder:{rel}" + ("" if same_event else ":cross-event")
    if same_event and (t.raw or {}).get("negRisk") is True and (c.raw or {}).get("negRisk") is True:
        if len(listed(world, t.series, as_of)) == 2:
            return "EQUIVALENT", "complement"
        return "BOUND", "exclusive-field"
    return None, "no-structure"
