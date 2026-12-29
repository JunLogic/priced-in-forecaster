"""An LLM-backed input selector for E1 (discovery test on real data).

Given a target market (title + rules only, never its price) and retrieved
candidates, ask the model which k markets' prices are most informative about
the target. The model sees no prices, so the test isolates *discovery*.
"""

from __future__ import annotations

import json
from typing import Optional

from ..data.store import MarketStore
from ..nl.llm import LLM
from ..nl.planner import extract_json
from ..nl.retrieval import retrieve_as_of

__all__ = ["make_llm_selector", "SELECTOR_SYSTEM"]

SELECTOR_SYSTEM = """You select prediction markets whose prices would be most informative about a TARGET market.
Informative means: their probabilities move together with the target's (same driver, logical
relationship, or strong causal link), in either direction. You see only titles and rules, never prices.
Return JSON: {"selected": [market ids copied exactly from the candidates], "reasons": {id: short reason}}."""


def make_llm_selector(llm: LLM, store: MarketStore, as_of_fn, n_candidates: int = 60):
    """Return selector(target_id, k) -> list of ids. ``as_of_fn(target_id)`` gives the as-of time."""

    def selector(target_id: str, k: int) -> list[str]:
        as_of = as_of_fn(target_id)
        tgt = store.get_market(target_id)
        hits = retrieve_as_of(store, f"{tgt.title} {tgt.rules[:300]}", as_of, k=n_candidates, exclude=[target_id])
        cand = "\n".join(f"{h.market.id} | {h.market.title} | {' '.join(h.market.rules.split())[:160]}" for h in hits)
        user = (f"TARGET: {tgt.title}\nRULES: {' '.join(tgt.rules.split())[:600]}\n\n"
                f"Choose exactly {k} markets.\nCANDIDATES:\n{cand}")
        try:
            d = extract_json(llm.complete(SELECTOR_SYSTEM, user))
            ids = [i for i in d.get("selected", []) if i in {h.market.id for h in hits}]
        except Exception:
            ids = []
        for h in hits:  # top up with retrieval order if the model returned too few
            if len(ids) >= k:
                break
            if h.market.id not in ids:
                ids.append(h.market.id)
        return ids[:k]

    return selector
