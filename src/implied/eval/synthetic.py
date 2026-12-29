"""Synthetic market universes with known ground truth (E5: harness validation).

Generative model
----------------
* K latent factors F_k follow independent Brownian motions over D days.
* Market i has sparse loadings w_i (one primary factor, sometimes a secondary)
  and an idiosyncratic Brownian term e_i. It resolves YES iff
  z_i(D) = w_i . F(D) + e_i(D) > c_i.
* Its fair price at day t is P(z_i(D) > c_i | F(t), e_i(t)), and the traded
  price adds logit-space noise (thin markets are noisier).
* Text: each factor has TWO disjoint vocabularies (synonym sets). A market's
  title draws words from one of them at random, plus occasional words from an
  unrelated factor (misleading text) and generic filler. Lexical similarity
  therefore finds only half the related markets, while a selector that knows
  the synonym mapping (a stand-in for an LLM's semantic knowledge) finds all.

If the evaluation harness cannot rank oracle > semantic > lexical > random on
this data, it lacks the power to say anything about real markets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.stats import norm

from ..data.models import Market, PricePoint
from ..data.store import MarketStore
from ..nl.retrieval import TfidfRetriever

__all__ = ["SyntheticUniverse", "make_universe", "selectors_for"]

_VOCAB = [
    (["election", "ballot", "parliament", "premier"], ["vote", "polling", "legislature", "leader"]),
    (["inflation", "rates", "central", "bank"], ["prices", "hike", "monetary", "fed"]),
    (["oil", "crude", "barrel", "opec"], ["petroleum", "brent", "refinery", "energy"]),
    (["strait", "shipping", "tanker", "naval"], ["blockade", "maritime", "convoy", "port"]),
    (["chip", "semiconductor", "export", "fab"], ["silicon", "wafer", "foundry", "controls"]),
    (["drought", "harvest", "wheat", "crop"], ["rainfall", "grain", "yield", "farm"]),
    (["tariff", "trade", "customs", "import"], ["duties", "levy", "quota", "embargo"]),
    (["pandemic", "virus", "outbreak", "vaccine"], ["infection", "epidemic", "cases", "health"]),
    (["satellite", "launch", "orbit", "rocket"], ["space", "booster", "payload", "spacecraft"]),
    (["strike", "union", "wages", "labour"], ["walkout", "workers", "dispute", "picket"]),
]
_FILLER = ["will", "before", "announce", "report", "official", "major", "new", "first", "above", "below",
           "quarter", "year", "end", "level", "record", "data", "confirmed", "global"]


@dataclass
class SyntheticUniverse:
    store: MarketStore
    loadings: np.ndarray  # (n_markets, K)
    primary: np.ndarray  # primary factor per market
    vocab_side: np.ndarray  # which synonym set each title used
    ids: list = field(default_factory=list)
    start: int = 0
    days: int = 0

    def oracle_related(self, i: int, k: int) -> list[str]:
        W = self.loadings
        sims = W @ W[i] / (np.linalg.norm(W, axis=1) * np.linalg.norm(W[i]) + 1e-12)
        sims[i] = -np.inf
        return [self.ids[j] for j in np.argsort(-sims)[:k]]


def make_universe(n_markets: int = 240, n_factors: int = 8, days: int = 120, seed: int = 0,
                  secondary_prob: float = 0.35, mislead_prob: float = 0.25, idio_scale: float = 0.6,
                  price_noise: float = 0.08, start_ts: int = 1_767_225_600, path: str = ":memory:") -> SyntheticUniverse:
    if n_factors > len(_VOCAB):
        raise ValueError(f"at most {len(_VOCAB)} factors")
    rng = np.random.default_rng(seed)
    K, D = n_factors, days
    F = np.cumsum(rng.normal(0, 1 / np.sqrt(D), size=(D, K)), axis=0)  # Var F(D) = 1
    W = np.zeros((n_markets, K))
    primary = rng.integers(0, K, size=n_markets)
    for i in range(n_markets):
        W[i, primary[i]] = rng.choice([-1, 1]) * rng.uniform(0.7, 1.2)
        if rng.random() < secondary_prob:
            j = (primary[i] + rng.integers(1, K)) % K
            W[i, j] = rng.choice([-1, 1]) * rng.uniform(0.2, 0.5)
    E = np.cumsum(rng.normal(0, idio_scale / np.sqrt(D), size=(D, n_markets)), axis=0)
    tot_var = (W ** 2).sum(1) + idio_scale ** 2
    c = rng.normal(0, 0.8, size=n_markets) * np.sqrt(tot_var)
    store = MarketStore(path)
    markets, prices, ids = [], [], []
    side = rng.integers(0, 2, size=n_markets)
    for i in range(n_markets):
        words = list(rng.choice(_VOCAB[primary[i]][side[i]], size=2, replace=False))
        sec = np.flatnonzero((W[i] != 0) & (np.arange(K) != primary[i]))
        if len(sec):
            words.append(rng.choice(_VOCAB[sec[0]][rng.integers(0, 2)]))
        if rng.random() < mislead_prob:
            other = (primary[i] + rng.integers(1, K)) % K
            words.append(rng.choice(_VOCAB[other][rng.integers(0, 2)]))
        words += list(rng.choice(_FILLER, size=3, replace=False))
        rng.shuffle(words)
        mid = f"synth:{i:04d}"
        ids.append(mid)
        z_final = W[i] @ F[-1] + E[-1, i]
        markets.append(Market(id=mid, venue="synthetic", title=" ".join(words).capitalize() + "?",
                              rules="Synthetic market.", category=f"f{primary[i]}", open_time=start_ts,
                              close_time=start_ts + D * 86400, outcome=int(z_final > c[i]), volume=1000.0))
        for t in range(D):
            remaining = tot_var[i] * (D - 1 - t) / D + 1e-6
            fair = norm.cdf((W[i] @ F[t] + E[t, i] - c[i]) / np.sqrt(remaining))
            fair = np.clip(fair, 0.003, 0.997)
            noisy = 1 / (1 + np.exp(-(np.log(fair / (1 - fair)) + rng.normal(0, price_noise))))
            prices.append(PricePoint(mid, start_ts + t * 86400, price=float(noisy)))
    store.upsert_markets(markets)
    store.insert_prices(prices)
    return SyntheticUniverse(store, W, primary, side, ids, start_ts, D)


def selectors_for(u: SyntheticUniverse, seed: int = 0) -> dict:
    """Oracle, simulated-semantic (LLM stand-in), lexical TF-IDF and random selectors."""
    rng = np.random.default_rng(seed)
    pool = u.store.all_markets()
    by_id = {m.id: m for m in pool}
    tfidf = TfidfRetriever().fit(pool)
    syn_to_factor = {w: k for k, (a, b) in enumerate(_VOCAB) for w in a + b}

    def factors_in(text: str) -> set:
        return {syn_to_factor[w] for w in text.lower().replace("?", "").split() if w in syn_to_factor}

    def oracle(t: str, k: int):
        return u.oracle_related(u.ids.index(t), k)

    def lexical(t: str, k: int):
        hits = tfidf.search(by_id[t].title, k=k + 1)
        return [h.market.id for h in hits if h.market.id != t][:k]

    def semantic(t: str, k: int):
        # Knows synonyms -> factors from TEXT ONLY (no loadings): rank by factor-set overlap, tie-break lexically.
        fs = factors_in(by_id[t].title)
        lex = {h.market.id: h.score for h in tfidf.search(by_id[t].title, k=len(pool))}
        scored = []
        for m in pool:
            if m.id == t:
                continue
            overlap = len(fs & factors_in(m.title))
            scored.append((overlap, lex.get(m.id, 0.0), m.id))
        scored.sort(reverse=True)
        return [s[2] for s in scored[:k]]

    def random(t: str, k: int):
        others = [i for i in u.ids if i != t]
        return list(rng.choice(others, size=k, replace=False))

    return {"oracle": oracle, "semantic (simulated LLM)": semantic, "lexical tf-idf": lexical, "random": random}
