"""Formula B2 with the weights of the fit behind the stored B5 forecasts (``b2.json``, written by ``scripts/local30b/freeze_formula.py``).

A logistic regression on 32 standardised columns. Never refitted here. ``b2.json`` holds the weights, where they come from and the hashes; the
script that wrote it compared them with the stored forecasts of the 460 test questions (no answer file is opened for that).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

FILE = Path(__file__).with_name("b2.json")


@lru_cache(maxsize=1)
def weights() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8"))


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def predict(features: Mapping, topic: str, w: Mapping = None) -> float:
    """The probability of YES. ``features``: as ``outcomes.facts.Builder.features`` makes them. ``n_headlines`` never counts (always 0 in the fit)."""
    w = w or weights()
    f, z = dict(features, topic=topic), w["intercept"]
    for c in w["columns"]:
        if "is" in c:
            x = float(f.get(c["name"]) == c["is"])
        else:
            if c["name"] not in f:
                raise KeyError(f"feature {c['name']} is missing: the formula would silently use 0")
            x = float(f[c["name"]])
        z += c["weight"] * (x - c["mean"]) / c["scale"]
    return min(max(sigmoid(z), w["clip"][0]), w["clip"][1])


def compare(rows: Sequence[Mapping], stored: Mapping[str, float]) -> float:
    """The largest difference from stored forecasts of the same rows."""
    return max(abs(predict(r["features"], r["topic"]) - stored[r["row_id"]]) for r in rows)
