"""Sensitivity check (review): re-cluster the fresh new-event bootstrap by recurring template and by
underlying, instead of by event. Reads only eval/results/fresh-v1.1-none.json; imports nothing from implied.

Usage: python scripts/review/template_clusters.py
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EPS = 1e-4
MONTHS = r"(january|february|march|april|may|june|july|august|september|october|november|december)"


def kl(y, p):
    p = min(max(p, EPS), 1 - EPS)
    return (y * math.log(y / p) if y > 0 else 0.0) + ((1 - y) * math.log((1 - y) / (1 - p)) if y < 1 else 0.0)


def template(slug):
    s = re.sub(MONTHS + r"(-\d{1,2})?", "", slug)
    s = re.sub(r"\d{4}|\d+", "", s)
    return re.sub(r"-+", "-", s).strip("-")


def underlying(slug):
    for key, pat in (("bitcoin", "bitcoin"), ("ethereum", "ethereum"), ("tweets", "tweets"),
                     ("gpu-rental", "rental-price"), ("nvidia-ceo", "jensen")):
        if pat in slug:
            return key
    return template(slug)


def boot(v, clusters, n_boot=2000, seed=0):
    v = np.asarray(v, float)
    g = defaultdict(list)
    for i, c in enumerate(clusters):
        g[c].append(i)
    idx = list(g.values())
    sums, cnts = np.array([v[x].sum() for x in idx]), np.array([len(x) for x in idx])
    pick = np.random.default_rng(seed).integers(0, len(idx), size=(n_boot, len(idx)))
    b = sums[pick].sum(1) / cnts[pick].sum(1)
    return v.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975), len(idx)


def main():
    d = json.loads(Path("eval/results/fresh-v1.1-none.json").read_text(encoding="utf-8"))
    rows = [r for r in d["tasks"] if r["cohort"] == "new_events"]
    print("| Arm | Baseline | Clustering | Clusters | KL improvement, all [95% CI] |\n|---|---|---|---:|---|")
    for arm, label in (("app", "Calculator-only"), ("app_fallback", "Calculator+fallback")):
        for base in ("heuristic", "nearest"):
            diff = []
            for r in rows:
                ln = kl(r["truth"], r["systems"]["nearest"]["p"])
                pa, pb = r["systems"][arm]["p"], r["systems"][base]["p"]
                diff.append((ln if pb is None else kl(r["truth"], pb)) - (ln if pa is None else kl(r["truth"], pa)))
            for name, fn in (("event (registered)", lambda s: s), ("template", template), ("underlying", underlying)):
                m, lo, hi, k = boot(diff, [fn(r["event"]) for r in rows])
                print(f"| {label} | {base} | {name} | {k} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
