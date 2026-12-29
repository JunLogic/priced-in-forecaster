"""Independent recomputation of the RESULTS_v1.1.md fresh-window tables (review item 2).

Reads only eval/results/fresh-v1.1-none.json and RESULTS_v1.1.md. Imports nothing from `implied`:
the KL loss, abstention filling, pairing and event-clustered bootstrap are re-implemented here from
the pre-registered definitions (eval/TEST_LOG.md, BUILD.md §6).

Checks, for each cohort x arm:
  * every published table cell (aggregate, paired improvement, range calibration, type/stratum rows,
    decision counts and the headline table) is regenerated and must appear verbatim in RESULTS_v1.1.md;
  * point estimates must match exactly; CIs are recomputed twice: with the registered scheme
    (2,000 draws, numpy default_rng(0), cluster resampling of per-event sums) and with an
    independent RNG (numpy MT19937, seed 20261129, 20,000 draws) to show they are not seed artefacts.

Usage: python scripts/review/recompute_v11.py [--results eval/results/fresh-v1.1-none.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EPS = 1e-4
COHORTS = {"new_events": "New events (strict D-22)",
           "continuing_events": "Continuing events, unseen dates (temporal holdout only)"}
ARMS = {"app": "Calculator-only", "app_fallback": "Calculator+fallback"}
BASELINES = ("heuristic", "nearest")


def kl(y: float, p: float) -> float:
    """Binary KL(y || p) with p clipped to [1e-4, 1 - 1e-4], as registered."""
    p = min(max(p, EPS), 1 - EPS)
    out = 0.0
    if y > 0:
        out += y * math.log(y / p)
    if y < 1:
        out += (1 - y) * math.log((1 - y) / (1 - p))
    return out


def sq(y: float, p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return (y - p) ** 2


# ------------------------------------------------------------------ bootstrap
def _groups(clusters):
    g = defaultdict(list)
    for i, c in enumerate(clusters):
        g[c].append(i)
    return list(g.values())


def boot_registered(values, clusters, n_boot=2000, seed=0):
    """Registered scheme: resample events with replacement, ratio of summed values to summed counts."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return None
    idx = _groups(clusters)
    sums = np.array([v[g].sum() for g in idx])
    cnts = np.array([len(g) for g in idx])
    pick = np.random.default_rng(seed).integers(0, len(idx), size=(n_boot, len(idx)))
    b = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(v.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def boot_independent(values, clusters, n_boot=20000, seed=20261129):
    """Same estimand, different generator (MT19937, not the registered PCG64), seed and draw count."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return None
    idx = _groups(clusters)
    sums = np.array([v[g].sum() for g in idx])
    cnts = np.array([len(g) for g in idx])
    rng = np.random.Generator(np.random.MT19937(seed))
    b = np.empty(n_boot)
    for start in range(0, n_boot, 2000):  # chunks keep memory flat for many clusters
        pick = rng.integers(0, len(idx), size=(min(2000, n_boot - start), len(idx)))
        b[start:start + len(pick)] = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(v.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


# ------------------------------------------------------------------ scoring
def score(rows, arm):
    """Per-task KL/SE for app (chosen arm), heuristic, nearest; abstentions take the nearest loss."""
    out = {}
    near = [(kl(r["truth"], r["systems"]["nearest"]["p"]), sq(r["truth"], r["systems"]["nearest"]["p"]))
            for r in rows]
    for name, key in (("app", arm), ("heuristic", "heuristic"), ("nearest", "nearest")):
        L, S, A = [], [], []
        for r, (nl, ns) in zip(rows, near):
            p = r["systems"][key].get("p")
            if p is None:
                L.append(nl), S.append(ns), A.append(False)
            else:
                L.append(kl(r["truth"], p)), S.append(sq(r["truth"], p)), A.append(True)
        out[name] = (np.array(L), np.array(S), np.array(A))
    return out


def inside(r, arm):
    rg = r["systems"][arm].get("range")
    if not rg:
        return None
    return rg[0] - 1e-9 <= r["truth"] <= rg[1] + 1e-9


# ------------------------------------------------------------------ formatting (as in RESULTS_v1.1.md)
def pct(x):
    return f"{100 * x:.1f}%"


def ci_pct(t):
    return f"[{pct(t[1])}, {pct(t[2])}]"


def signed(x):
    return f"{x:+.4f}"


def ci_signed(t):
    return f"{signed(t[0])} [{signed(t[1])}, {signed(t[2])}]"


def frac(k, n, t):
    return f"{k}/{n} · {pct(k / n)} {ci_pct(t)}"


# ------------------------------------------------------------------ main
def analyse(rows, arm, boot):
    ev = [r["event"] for r in rows]
    s = score(rows, arm)
    La, Sa, Aa = s["app"]
    res = {"n": len(rows), "events": len(set(ev)), "cells": {}}
    c = res["cells"]
    c["coverage"] = frac(int(Aa.sum()), len(rows), boot(Aa.astype(float), ev))
    c["aggregate"] = {}
    for name in ("app", "heuristic", "nearest"):
        L, S, A = s[name]
        cov = frac(int(A.sum()), len(rows), boot(A.astype(float), ev))
        c["aggregate"][name] = (cov, f"{L.mean():.4f}", f"{L[Aa].mean():.4f}", f"{S.mean():.4f}",
                                f"{S[Aa].mean():.4f}")
    c["vs"] = {}
    for b in BASELINES:
        Lb, _, Ab = s[b]
        d = Lb - La
        both = Aa & Ab
        c["vs"][b] = (ci_signed(boot(d, ev)),
                      ci_signed(boot(d[both], [e for e, k in zip(ev, both) if k])))
    ins = [(inside(r, arm), e) for r, e in zip(rows, ev)]
    ins = [(x, e) for x, e in ins if x is not None]
    k = sum(x for x, _ in ins)
    c["range"] = frac(k, len(ins), boot([float(x) for x, _ in ins], [e for _, e in ins]))
    c["fallbacks"] = sum(r["systems"][arm].get("case") == "fallback" for r in rows)
    c["errors"] = sum(r["systems"][arm].get("case") == "error" for r in rows)
    fam = defaultdict(int)
    for r in rows:
        fam[r["systems"][arm].get("family") or r["systems"][arm].get("case")] += 1
    c["families"] = dict(sorted(fam.items()))
    groups = {}
    for key in ("type", "stratum"):
        g = defaultdict(list)
        for i, r in enumerate(rows):
            g[r[key]].append(i)
        for name, idx in sorted(g.items()):
            idx = np.array(idx)
            e = [ev[i] for i in idx]
            cov = frac(int(Aa[idx].sum()), len(idx), boot(Aa[idx].astype(float), e))
            vn = ci_signed(boot(s["nearest"][0][idx] - La[idx], e))
            vh = ci_signed(boot(s["heuristic"][0][idx] - La[idx], e))
            gi = [(inside(rows[i], arm), ev[i]) for i in idx]
            gi = [(x, ee) for x, ee in gi if x is not None]
            rc = frac(sum(x for x, _ in gi), len(gi), boot([float(x) for x, _ in gi], [ee for _, ee in gi])) \
                if gi else "—"
            groups[f"{key} · {name}"] = (f"{len(idx)} · {len(set(e))}", cov, vn, vh, rc)
    c["groups"] = groups
    return res


def published_lines(res, arm, cohort_label):
    """The exact strings RESULTS_v1.1.md should contain for this cohort and arm."""
    a = ARMS[arm]
    c = res["cells"]
    lines = []
    for name, label in (("app", "app"), ("heuristic", "heuristic"), ("nearest", "nearest")):
        cov, kla, klo, sea, seo = c["aggregate"][name]
        lines.append(f"| {a} · {label} | {cov} | {kla} | {klo} | {sea} | {seo} |")
    for b in BASELINES:
        lines.append(f"| {a} | {b} | {c['vs'][b][0]} | {c['vs'][b][1]} |")
    lines.append(f"| {a} | {c['range']} |")  # prefix of the calibration row
    for g, (te, cov, vn, vh, rc) in c["groups"].items():
        lines.append(f"| {a} | {g} | {te} | {cov} | {vn} | {vh} | {rc} |")
    fam = c["families"]
    order = sorted(fam)
    dec = ", ".join(f"{fam[k]:,} {k.replace('_', ' ')}" for k in order)
    lines.append(f"{cohort_label}, {a} decisions · {dec}.")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("eval/results/fresh-v1.1-none.json"))
    ap.add_argument("--report", type=Path, default=Path("RESULTS_v1.1.md"))
    ap.add_argument("--skip-independent", action="store_true", help="skip the 20,000-draw second bootstrap")
    args = ap.parse_args(argv)
    data = json.loads(args.results.read_text(encoding="utf-8"))
    report = args.report.read_text(encoding="utf-8")
    tasks = data["tasks"]
    mismatches = []
    print(f"# Independent recomputation of {args.report}\n")
    print(f"Source: `{args.results}` · {len(tasks)} task records · commit `{data['meta']['commit']}` · "
          f"padding {data['meta']['reconstruction_padding']}\n")
    for cohort, label in COHORTS.items():
        rows = [r for r in tasks if r["cohort"] == cohort]
        print(f"## {label}: {len(rows)} tasks · {len({r['event'] for r in rows})} events\n")
        for arm in ARMS:
            res = analyse(rows, arm, boot_registered)
            # cross-check against the summary stored in the same JSON (point estimates only)
            js = data["cohorts"][cohort][arm]["systems"]
            s = score(rows, arm)
            for name in ("app", "heuristic", "nearest"):
                if abs(js[name]["kl_all"] - s[name][0].mean()) > 1e-12:
                    mismatches.append(f"{cohort}/{arm}/{name}: kl_all JSON {js[name]['kl_all']} vs {s[name][0].mean()}")
            expected = published_lines(res, arm, label)
            missing = [ln for ln in expected if ln not in report]
            # headline table row (one per cohort, both arms)
            print(f"### {ARMS[arm]}\n")
            print(f"- coverage {res['cells']['coverage']}")
            for b in BASELINES:
                print(f"- KL improvement vs {b}: all {res['cells']['vs'][b][0]} · answered {res['cells']['vs'][b][1]}")
            print(f"- hidden price inside displayed range {res['cells']['range']}")
            print(f"- fallbacks {res['cells']['fallbacks']} · errors {res['cells']['errors']} · "
                  f"decisions {res['cells']['families']}")
            print(f"- published strings checked: {len(expected)} · missing from report: {len(missing)}")
            for ln in missing:
                print(f"  - MISSING: `{ln}`")
                mismatches.append(f"{cohort}/{arm}: {ln}")
            if not args.skip_independent:
                ind = analyse(rows, arm, boot_independent)
                print("- independent bootstrap (MT19937, seed 20261129, 20,000 draws):")
                print(f"  coverage {ind['cells']['coverage']}")
                for b in BASELINES:
                    print(f"  vs {b}: all {ind['cells']['vs'][b][0]} · answered {ind['cells']['vs'][b][1]}")
                print(f"  inside range {ind['cells']['range']}")
            print()
        # headline row
        a, f = (analyse(rows, arm, boot_registered)["cells"] for arm in ARMS)
        n, ne = len(rows), len({r["event"] for r in rows})
        cov = lambda c: c["coverage"].rsplit(" [", 1)[0]  # noqa: E731
        head = (f"| {label} | {n} · {ne} | {cov(a)} | {cov(f)} | {a['vs']['heuristic'][0]} | "
                f"{f['vs']['heuristic'][0]} |")
        ok = head in report
        print(f"Headline row {'found' if ok else 'MISSING'}: `{head}`\n")
        if not ok:
            mismatches.append(f"headline {cohort}: {head}")
    print("## Verdict\n")
    if mismatches:
        print(f"{len(mismatches)} mismatches:")
        for m in mismatches:
            print(f"- {m}")
        return 1
    print("All regenerated cells appear verbatim in the report; JSON point estimates match to 1e-12.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
