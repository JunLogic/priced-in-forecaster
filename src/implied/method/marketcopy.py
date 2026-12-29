"""Market-copy check: is the agent adding anything to the market price, or copying it?

    python -m implied.method market-copy --records records.jsonl [...] --targets <bank> [...] [--resolutions r.jsonl ...]
        [--now TS] [--out report.json] [--md report.md]

For each arm (runner and model) and each forecast-mode target, with p = the market price at as_of, q = the agent's
forecast and d = q - p, two linear regressions (ordinary least squares, intercept included):

    outcome (0/1)       = a + b * p + c * d + e      (needs a resolved outcome: ``resolve``)
    price at as_of + 7d = a + b * p + c * d + e      (needs a resolved t+7 price)

Scale: the PROBABILITY scale, not the logit. The outcome is 0 or 1, so a logit regression of it is a different model (and
needs clipping at 0/1 prices); on the probability scale c reads directly: c = 0 means the agent's departure from the market
carries no information about the outcome, c = 1 means each unit of departure is fully realised, and b near 1 means the market
itself is calibrated. The t+7 price is regressed the same way so the two rows are comparable. The coefficient to read is
``c`` (the deviation coefficient), with its 95% interval.

Standard errors are CLUSTERED by ``cluster_id`` (``scoring.cluster_of``: the target's cluster_id, else its event), CR1 sandwich:
V = G/(G-1) * (N-1)/(N-K) * (X'X)^-1 [sum_g X_g' u_g u_g' X_g] (X'X)^-1, numpy only. The interval is c +/- t(G-1) * se (the
t quantile from scipy, already a dependency). Below ``MIN_CLUSTERS`` clusters the interval is still printed but labelled SMOKE.

Guard: when var(d) is about 0 (``DEV_VAR_MIN``) the agent copies the market and no coefficient is reported: "deviation
undefined: agent copies the market". The same is said when the design is rank deficient or has too few clusters.
Smoke numbers are not results.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import scoring
from .scoring import TargetIndex, arm_of, build_rows, load_records, load_resolutions, parse_now

__all__ = ["cr1_ols", "market_copy_fit", "market_copy", "main"]

MARKETCOPY_VERSION = "marketcopy-v0.1"
DEV_VAR_MIN = 1e-6               # var(q - p) below this (sd 0.001): the agent copies the market
MIN_CLUSTERS = 20                # as the scorers: a 95% interval is a result only from this many clusters
COPY_MSG = "deviation undefined: agent copies the market"
TARGETS = (("outcome", "market", "outcome (0/1)"), ("price_t_plus_7", "no_change", "price at as_of + 7 days"))


def cr1_ols(X: np.ndarray, y: np.ndarray, clusters: Sequence) -> dict:
    """OLS of y on X (the caller adds the intercept column) with the CR1 cluster-robust covariance.
    Returns beta, se, cov, n, n_clusters, k. Raises ValueError when X'X is singular or there is one cluster."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    labels = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    g = np.array([labels[c] for c in clusters])
    G = len(labels)
    if G < 2:
        raise ValueError("fewer than 2 clusters")
    if n <= k or np.linalg.matrix_rank(X) < k:
        raise ValueError("design is rank deficient")
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((k, k))
    for c in range(G):
        s = X[g == c].T @ u[g == c]
        meat += np.outer(s, s)
    cov = G / (G - 1) * (n - 1) / (n - k) * xtx_inv @ meat @ xtx_inv
    return {"beta": beta, "se": np.sqrt(np.diag(cov)), "cov": cov, "n": n, "n_clusters": G, "k": k}


def market_copy_fit(p: Sequence[float], q: Sequence[float], y: Sequence[float], clusters: Sequence) -> dict:
    """The regression y ~ 1 + p + d for one arm and one target, or the reason there is none."""
    p, q, y = (np.asarray(v, float) for v in (p, q, y))
    d = q - p
    out = {"n_records": int(len(y)), "n_clusters": len(set(clusters)), "sd_d": float(d.std()) if len(d) else None,
           "mean_d": float(d.mean()) if len(d) else None}
    if len(y) == 0:
        return {**out, "status": "nothing to fit", "note": "no resolved records"}
    if float(d.var()) < DEV_VAR_MIN:
        return {**out, "status": "copier", "note": COPY_MSG}
    try:
        f = cr1_ols(np.column_stack([np.ones(len(y)), p, d]), y, list(clusters))
    except ValueError as e:
        return {**out, "status": "undefined", "note": f"deviation undefined: {e}"}
    from scipy.stats import t as tdist
    crit = float(tdist.ppf(0.975, f["n_clusters"] - 1))
    b, se = f["beta"], f["se"]
    ci = lambda i: [float(b[i] - crit * se[i]), float(b[i] + crit * se[i])]
    return {**out, "status": "ok" if f["n_clusters"] >= MIN_CLUSTERS else "smoke",
            "intercept": float(b[0]), "coef_p": float(b[1]), "se_p": float(se[1]), "ci95_p": ci(1),
            "coef_d": float(b[2]), "se_d": float(se[2]), "ci95_d": ci(2), "t_crit": crit,
            "significant_d": bool(not ci(2)[0] <= 0.0 <= ci(2)[1]),
            "note": None if f["n_clusters"] >= MIN_CLUSTERS else
            f"SMOKE: {f['n_clusters']} clusters (< {MIN_CLUSTERS}); the interval is not a result"}


def market_copy(records, index: TargetIndex, resolutions: Optional[dict] = None, now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    report = {"version": MARKETCOPY_VERSION, "scorer": scoring.SCORER_VERSION, "now": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
              "model": "y = a + b*p + c*d, probability scale, OLS; d = q - p; CR1 SEs clustered by cluster_id (t, G-1 df)",
              "scale": "probability (not logit): the outcome is 0/1 and c then reads directly", "arms": {}}
    arms: dict = {}
    for r in records:
        arms.setdefault(arm_of(r), []).append(r)
    for arm, recs in sorted(arms.items()):
        report["arms"][arm] = {}
        for kind, base, label in TARGETS:
            rows, out_of = build_rows(recs, index, "forecast", kind, [base], ["brier"], None, resolutions, now)
            fit = market_copy_fit([r["baselines"][base] for r in rows], [r["q"] for r in rows], [r["y"] for r in rows],
                                  [r["cluster"] for r in rows])
            report["arms"][arm][kind] = {"target": label, "pending": len(out_of["pending"]), **fit}
    return report


def to_markdown(report: dict) -> str:
    lines = [f"### Market-copy check ({report['version']}, {report['scorer']})", "",
             f"{report['model']}. Read c: 0 = the departure from the market carries no information; positive and significant = "
             "the agent adds information beyond the price. Smoke numbers are not results.", "",
             "| arm | target | records | clusters | sd(q-p) | c (deviation) | 95% CI | b (price) | |", "|---|---|---|---|---|---|---|---|---|"]
    for arm, ts in report["arms"].items():
        for kind, r in ts.items():
            if "coef_d" in r:
                lines.append(f"| {arm} | {kind} | {r['n_records']} | {r['n_clusters']} | {r['sd_d']:.4f} | {r['coef_d']:+.3f} | "
                             f"[{r['ci95_d'][0]:+.3f}, {r['ci95_d'][1]:+.3f}] | {r['coef_p']:+.3f} | {r['note'] or ''} |")
            else:
                lines.append(f"| {arm} | {kind} | {r['n_records']} | {r['n_clusters']} | "
                             f"{'' if r['sd_d'] is None else format(r['sd_d'], '.4f')} | {r['note']} | | | |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """0 a report was written, 1 nothing could be fitted, 2 usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method market-copy", description=__doc__.split("\n")[0])
    ap.add_argument("--records", required=True, nargs="+")
    ap.add_argument("--targets", required=True, nargs="+", help="targets.jsonl file(s) or bank folder(s)")
    ap.add_argument("--resolutions", nargs="+", default=[], help="JSONL or the resolver chain")
    ap.add_argument("--now", help="UTC time to score at (default: the clock)")
    ap.add_argument("--out", help="write the report (JSON)")
    ap.add_argument("--md", help="write the markdown table")
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        records, bad = load_records(a.records)
        report = market_copy(records, TargetIndex.load(a.targets), load_resolutions(a.resolutions), parse_now(a.now))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    report["invalid_records"] = bad
    md = to_markdown(report)
    for path, text in ((a.out, json.dumps(report, indent=1) + "\n"), (a.md, md)):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
    print(md if a.out else json.dumps(report, indent=1))
    return 0 if any(r.get("status") in ("ok", "smoke") for ts in report["arms"].values() for r in ts.values()) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
