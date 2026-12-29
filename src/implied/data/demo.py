"""An offline demo universe of ILLUSTRATIVE markets.

None of these are live markets and none of the prices are real. They exist so
that retrieval, planning and the end-to-end engine can be exercised without
network access, and so tests are deterministic.
"""

from __future__ import annotations

import numpy as np

from .models import Market, PricePoint, to_ts
from .store import MarketStore

__all__ = ["DEMO_MARKETS", "demo_store", "DEMO_AS_OF"]

DEMO_AS_OF = to_ts("2026-10-20T00:00:00Z")
_START = to_ts("2026-03-01T00:00:00Z")
_DAY = 86400

# (id, title, rules, category, final_mid, half_spread, volume, close_date)
DEMO_MARKETS = [
    ("vic-coalition-govt", "Will the Coalition form government after the 2026 Victorian state election?",
     "Resolves YES if the Liberal–National Coalition forms government after the 2026 Victorian state election.", "politics", 0.39, 0.01, 50_000, "2026-12-31"),
    ("vic-wilson-premier", "Will Jess Wilson become Premier of Victoria after the 2026 election?",
     "Resolves YES if Jess Wilson is sworn in as Premier of Victoria following the 2026 state election.", "politics", 0.35, 0.01, 20_000, "2026-12-31"),
    ("vic-wilson-leader-exit", "Will Jess Wilson cease to be Victorian Liberal leader before polling day?",
     "Resolves YES if Jess Wilson stops being leader of the Victorian Liberal Party before the 2026 polling day for any reason.", "politics", 0.06, 0.01, 5_000, "2026-11-28"),
    ("vic-labor-govt", "Will Labor form government after the 2026 Victorian state election?",
     "Resolves YES if the Australian Labor Party forms government in Victoria after the 2026 election.", "politics", 0.58, 0.01, 45_000, "2026-12-31"),
    ("fed-dec-hike", "Will the Fed raise rates at the December 2026 FOMC meeting?",
     "Resolves YES if the FOMC raises the target range at its December 2026 meeting.", "economics", 0.07, 0.01, 120_000, "2026-12-09"),
    ("fed-dec-cut", "Will the Fed cut rates at the December 2026 FOMC meeting?",
     "Resolves YES if the FOMC lowers the target range at its December 2026 meeting.", "economics", 0.22, 0.01, 140_000, "2026-12-09"),
    ("hormuz-closure-q1", "Will the Strait of Hormuz be closed to commercial shipping before 31 March 2027?",
     "Resolves YES if commercial tanker traffic through the Strait of Hormuz is halted for at least 72 hours.", "geopolitics", 0.03, 0.01, 30_000, "2027-03-31"),
    ("brent-below-50", "Will Brent crude settle below $50 on 31 March 2027?",
     "Resolves YES if the front-month Brent settlement price on 31 March 2027 is below $50 per barrel.", "commodities", 0.09, 0.015, 15_000, "2027-03-31"),
    ("refinery-strike", "Will a major Saudi oil facility be struck by drones or missiles before April 2027?",
     "Resolves YES on credible reports of a strike causing damage to Saudi Aramco processing or export infrastructure.", "geopolitics", 0.11, 0.02, 8_000, "2027-04-01"),
    ("opec-cut", "Will OPEC+ announce a new production cut before February 2027?",
     "Resolves YES if OPEC+ announces a coordinated reduction of production quotas.", "commodities", 0.27, 0.02, 9_000, "2027-02-01"),
    ("china-invade-taiwan-2029", "Will China invade Taiwan before 2030?",
     "Resolves YES if PRC forces conduct an amphibious or airborne invasion of Taiwan's main island before 1 January 2030.", "geopolitics", 0.07, 0.02, 200_000, "2029-12-31"),
    ("china-blockade-taiwan-2029", "Will China blockade Taiwan before 2030?",
     "Resolves YES if the PRC enforces a naval or air blockade of Taiwan before 1 January 2030.", "geopolitics", 0.11, 0.03, 60_000, "2029-12-31"),
    ("taiwan-defence-3pct", "Will Taiwan's 2027 defence budget reach 3% of GDP?",
     "Resolves YES if Taiwan's enacted 2027 defence budget is at least 3% of GDP per official figures.", "geopolitics", 0.52, 0.06, 4_000, "2027-12-31"),
    ("us-defend-taiwan", "Will US forces engage in combat to defend Taiwan before 2030?",
     "Resolves YES if US military forces engage PRC forces in defence of Taiwan before 1 January 2030.", "geopolitics", 0.06, 0.02, 25_000, "2029-12-31"),
    ("us-taiwan-arms", "Will the US approve a Taiwan arms sale above $5bn in 2027?",
     "Resolves YES if a single US Foreign Military Sale to Taiwan above $5 billion is notified to Congress in 2027.", "geopolitics", 0.31, 0.04, 3_000, "2027-12-31"),
    ("rba-hike-dec", "Will the RBA raise the cash rate in December 2026?",
     "Resolves YES if the Reserve Bank of Australia raises the cash rate target at its December 2026 meeting.", "economics", 0.12, 0.02, 10_000, "2026-12-09"),
    ("nba-celtics", "Will the Celtics win the 2027 NBA Finals?",
     "Resolves YES if the Boston Celtics win the 2027 NBA Finals.", "sports", 0.14, 0.01, 300_000, "2027-06-30"),
    ("btc-150k", "Will Bitcoin trade above $150,000 before 2027?",
     "Resolves YES if BTC/USD trades above $150,000 on a major exchange before 1 January 2027.", "crypto", 0.08, 0.01, 500_000, "2026-12-31"),
    ("aus-recession", "Will Australia enter a technical recession in 2027?",
     "Resolves YES if ABS data shows two consecutive quarters of negative real GDP growth in 2027.", "economics", 0.13, 0.03, 6_000, "2028-03-31"),
    ("saudi-aramco-dividend-cut", "Will Saudi Aramco cut its base dividend before mid-2027?",
     "Resolves YES if Saudi Aramco announces a reduction in its quarterly base dividend before 30 June 2027.", "companies", 0.10, 0.03, 2_000, "2027-06-30"),
]


def demo_store(path: str = ":memory:", seed: int = 7) -> MarketStore:
    """Build a store of illustrative markets with daily logit-random-walk price paths."""
    rng = np.random.default_rng(seed)
    store = MarketStore(path)
    markets, prices = [], []
    n_days = (DEMO_AS_OF - _START) // _DAY + 1
    for mid, title, rules, cat, final, hs, vol, close in DEMO_MARKETS:
        m = Market(
            id=f"demo:{mid}", venue="demo", title=title,
            rules=rules + " ILLUSTRATIVE DEMO MARKET: not a real market; prices are synthetic.",
            category=cat, open_time=_START, close_time=to_ts(close), volume=float(vol),
            bid=final - hs, ask=final + hs, last_price=final,
        )
        markets.append(m)
        steps = rng.normal(0, 0.06, size=n_days)
        path_logit = np.log(final / (1 - final)) + np.cumsum(steps[::-1])[::-1] - steps[-1]
        for i in range(n_days):
            p = float(1 / (1 + np.exp(-path_logit[i])))
            prices.append(PricePoint(m.id, _START + i * _DAY, price=round(p, 4),
                                     bid=round(max(0.001, p - hs), 4), ask=round(min(0.999, p + hs), 4),
                                     volume=vol / n_days))
        # pin the as-of quote to the stated final mid
        prices[-1] = PricePoint(m.id, DEMO_AS_OF, price=final, bid=final - hs, ask=final + hs, volume=vol / n_days)
    store.upsert_markets(markets)
    store.insert_prices(prices)
    return store
