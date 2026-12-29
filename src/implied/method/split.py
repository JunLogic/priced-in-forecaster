"""Explore/confirm split of the live pilot, BY CLUSTER (WS-4e; the sealing module WS-7b imports this).

A cluster's split is a pure function of its id and a fixed, committed seed: ``sha256("<SPLIT_SEED>|<cluster id>")``
read as a number in [0, 1) is below ``EXPLORE_FRACTION`` -> explore, else confirm. Nothing else enters: not the
pull, not the other clusters of a pull, not their order or number. So a cluster keeps its split whichever pull it
comes from, adding clusters never moves another one, and anyone can recompute every assignment from the committed
candidate list alone. The realised share in a small pilot scatters around 70% (binomial); that is the price of
membership independence and is reported, never "fixed" by reassigning clusters.

Changing ``SPLIT_SEED`` or ``EXPLORE_FRACTION`` after the first pilot pull is committed would re-deal the split:
``SPLIT_VERSION`` names the pair, and the candidate files record it.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

__all__ = ["SPLIT_SEED", "EXPLORE_FRACTION", "SPLIT_VERSION", "EXPLORE", "CONFIRM", "split_value", "split_of",
           "split_counts"]

SPLIT_SEED = "method-v1-pilot-split-seed-20261213"
EXPLORE_FRACTION = 0.70
SPLIT_VERSION = f"split-v1:{SPLIT_SEED}:{EXPLORE_FRACTION}"
EXPLORE, CONFIRM = "explore", "confirm"


def split_value(cluster_id: str, seed: str = SPLIT_SEED) -> float:
    """The cluster's position in [0, 1): the first 64 bits of the SHA-256 of ``<seed>|<cluster_id>``."""
    if not cluster_id:
        raise ValueError("a split needs a cluster id")
    h = hashlib.sha256(f"{seed}|{cluster_id}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) / 2.0 ** 64


def split_of(cluster_id: str, seed: str = SPLIT_SEED, explore_fraction: float = EXPLORE_FRACTION) -> str:
    """``explore`` or ``confirm`` for one cluster id."""
    return EXPLORE if split_value(cluster_id, seed) < explore_fraction else CONFIRM


def split_counts(cluster_ids: Iterable[str]) -> dict:
    """{explore: n, confirm: n} over distinct cluster ids."""
    out = {EXPLORE: 0, CONFIRM: 0}
    for c in set(cluster_ids):
        out[split_of(c)] += 1
    return out
