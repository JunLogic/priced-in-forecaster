"""Structural answer keys on the 210 ladder sibling pairs of the prerequisite inventory (seed 20261205).

    python scripts/kalshi_confirm/check_ladder_sample.py [--pairs]

The inventory drew 50 eligible targets with seed 20261205; 25 of them were ladders by its own derivation. Their
(target, as-of) pairs are listed below; the siblings are those open at the as-of (at most 25). That gives the same
210 pairs. ``old`` applies the title rules the inventory used (``ladder_relation`` on same-event pairs, which
labelled 18), ``new`` the Kalshi rules. The hand review judged all 210 to be answer keys: 204 rungs of one
threshold ladder and 6 pairs of one exclusive seat-count partition. Read-only, no network.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

from implied.data.kalshi_world import load_kalshi_world
from implied.data.models import to_ts
from implied.forecaster import kalshi_structure as ks
from implied.forecaster.ladder import parse_key

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "feasibility"))
from labeller_quality import ladder_relation  # noqa: E402

DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
TARGETS = (
    ("KXAALA-27JANPLF-85.5", "2026-09-13"), ("KXNECORNYIELD-27JAN31-T175", "2026-09-02"),
    ("KXAFDSACHSEN-26SEP06-AL42", "2026-09-07"), ("KXSTREAMARRAY-26NOV08-T110", "2026-10-21"),
    ("KXDISNEYAPP-26DEC08-T123", "2026-11-19"), ("KXSPAINPSOECOUNT-26NOV29-AL120", "2026-11-19"),
    ("KXYUMTBFT-26OCT08-T104.5", "2026-09-28"), ("KXBUDLIGHTPOS-26DEC03-T88.5", "2026-11-05"),
    ("KXCOBUILDPERMITS-27JAN27-T32000", "2026-09-02"), ("KXALDICC-26DEC05-T96.5", "2026-11-17"),
    ("KXMSCOTTON-28JAN31-T1100000", "2026-10-07"), ("KXOER-26OCT14-T445.4", "2026-09-19"),
    ("KXJEFFRIESVOTES-27FEB01-AL252", "2026-11-13"), ("KXKLARCC-26NOV05-T80", "2026-10-26"),
    ("KXCAWEALTHTAXMOVD-CAWEALTHTAX26YES-YES-P22", "2026-10-06"), ("KXAZDATACENTERS-26DEC31-T188", "2026-10-31"),
    ("KXDKNGAPP-26DEC08-T229.5", "2026-11-14"), ("KXHARRISSTATEGOP-26NOV03-E0", "2026-10-04"),
    ("KXTACOMAMSRP-TOY-TACOMA-2027-T33000", "2026-10-24"), ("KXVOTESWEDEN-26SEP13CENTRE-4", "2026-09-03"),
    ("KXCART-26NOVGTV-10450000000", "2026-09-04"), ("KXRAINMINM-26NOV-2", "2026-11-10"),
    ("KXAAAGASM-26OCT31-4.80", "2026-10-13"), ("KXWMTFT-26NOV08-T92", "2026-10-18"),
    ("KXTRUMPIMPEACHCOUNT-29JAN20-AL2", "2026-11-18"),
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--pairs", action="store_true", help="list every pair")
    args = ap.parse_args()
    world = load_kalshi_world(args.db, window=("2026-09-01", "2026-11-30"))
    old, new, why, rows = Counter(), Counter(), Counter(), []
    for ticker, day in TARGETS:
        target, as_of = f"kalshi:{ticker}", to_ts(day)
        for sib in sorted(world.index.siblings(target, as_of)[:25]):
            keys = [parse_key(world.markets[m].title, None, world.cache.first_ts(m)) for m in (sib, target)]
            was = "BOUND" if ladder_relation(*keys) else None
            now, reason = ks.label(world, target, sib, as_of)
            old[str(was)] += 1
            new[str(now)] += 1
            why[reason] += 1
            rows.append((target[7:], sib[7:], was, now, reason))
    if args.pairs:
        for row in rows:
            print(*row, sep="\t")
    print(json.dumps({"targets": len(TARGETS), "pairs": len(rows), "old_rules": old, "new_rules": new,
                      "new_reasons": why, "missed": [r[:2] for r in rows if r[3] is None]}, indent=1))


if __name__ == "__main__":
    main()
