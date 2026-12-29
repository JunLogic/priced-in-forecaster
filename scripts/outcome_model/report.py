"""The tables of docs/model/RUNG_RESULTS.md, from the ledger and the saved forecasts (tuning rows only).

    report.py --data <snapshot>

Only configurations that already have their look are shown, so this costs no look. Every interval resamples whole
clusters (plan, section 7). The market's price is a yardstick on the official rows that have one, never a criterion.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from implied.outcome_model import data as D, ladder as G, looks as L  # noqa: E402
from implied.outcome_model.scoring import paired_interval, scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default=str(G.RUNS))
    ap.add_argument("--ledger", default=str(L.LEDGER))
    a = ap.parse_args()
    st = G.Store(D.version_of(a.data), a.runs, a.ledger)
    rows = D.load_rows(a.data, "tune")
    off, labels, price = D.primary(rows), D.load_labels(a.data, "tune", rows), D.load_yardstick(a.data, "tune", rows)
    y = np.array([labels[r["row_id"]]["outcome"] for r in off], float)
    cl = np.array([r["cluster_id"] for r in off])
    has = np.array([r["row_id"] in price for r in off])
    m = np.array([min(max(price.get(r["row_id"], 0.5), 0.01), 0.99) for r in off])
    train = D.load_rows(a.data, "train")
    tl = D.load_labels(a.data, "train", train)
    rate = float(np.average([tl[r["row_id"]]["outcome"] for r in train], weights=[r["weight"] for r in train]))
    lines, base = st.lines(), st.baseline()["name"]
    err = lambda p: (np.clip(p, 0.01, 0.99) - y) ** 2  # noqa: E731
    ci = lambda d, c: "{diff:.3f} [{lo:.3f}, {hi:.3f}]".format(**paired_interval(d, c))  # noqa: E731
    sg = lambda d, c: "{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(**paired_interval(d, c))  # noqa: E731
    f = {c: np.array([st.forecasts(c)[r["row_id"]] for r in off]) for c in lines}
    print(f"{len(L.read(a.ledger))} of {L.LIMIT} looks used. {len(off)} official tuning rows, {len(set(cl))} clusters, "
          f"{y.mean():.1%} YES (training: {rate:.1%}). Baseline: {base}.\n")
    print(f"| Run | Brier [95% interval] | Minus {base} [95% interval] | AUC | Calibration error | Average forecast | Look |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    k = np.full(len(y), rate)
    print(f"| always {rate:.2f} | {ci(err(k), cl)} | {sg(err(k) - err(f[base]), cl)} | 0.500 | | {rate:.2f} | |")
    for c in sorted(lines, key=lambda c: (lines[c]["rung"], c)):
        s = scores(f[c], y)
        print(f"| {c} | {ci(err(f[c]), cl)} | {'' if c == base else sg(err(f[c]) - err(f[base]), cl)} | {s['auc']:.3f} | {s['ece']:.3f} | "
              f"{f[c].mean():.2f} | {lines[c]['look']} |")
    print(f"\n### The {has.sum()} official rows that have a market price ({len(set(cl[has]))} clusters, {y[has].mean():.1%} YES)\n")
    print("| Forecast | Brier [95% interval] | Minus the market [95% interval] | Average distance from the price |\n|---|---:|---:|---:|")
    print(f"| **the market's price** | {ci(err(m)[has], cl[has])} | | |")
    for c in sorted(lines, key=lambda c: err(f[c])[has].mean()):
        print(f"| {c} | {ci(err(f[c])[has], cl[has])} | {sg((err(f[c]) - err(m))[has], cl[has])} | {np.abs(f[c] - m)[has].mean():.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
