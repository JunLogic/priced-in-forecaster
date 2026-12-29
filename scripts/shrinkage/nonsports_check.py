"""Non-sports scope check (D-48) for heuristic v1.2 vs v1.1. TRAIN ONLY, descriptive. Not a gate; changes nothing.

Reads ``runs/tasks/train_v1_d32/train_masked.jsonl`` and ``runs/shrinkage/table_train.jsonl`` (git-ignored) and opens
``pm.db`` read-only (``mode=ro``) for market titles and tags; the SHA-256 is checked before and after. No val, dev or
December file is opened.

Sports rules
* **Registered rule** (``splits.is_sports``): a market is sports if any Polymarket tag, or its category, is in
  ``splits.SPORTS``. This is the rule the D-32 builder used (``market_filter = not is_sports``), so train targets are
  0% sports under it by construction.
* **Title audit** (this script; a check of the registered rule, not a replacement): registered rule OR the title
  matches ``SPORTS_TITLE`` (league, competition and sport words). Matches are printed so they can be eyeballed.
* An event (``m.series`` else the market id) counts as sports if any of its markets does.

Slices outside D-48's named domains (sensitivity only): crypto/token markets (``CRYPTO`` tags or category) and
culture/entertainment (``CULTURE``).

v1.2 - v1.1: d = KL(v1.1) - KL(v1.2) per train task.
* OOF: the chosen option (logit, base rate, per stratum) refit in each of the 5 event-grouped folds of ``cv.py``
  (fold seed 0); checked against ``eval/shrinkage/train_cv.json``.
* In-sample: the frozen v1.2 constants (``q_v12`` in the table), fitted on all of train.
CIs: ``gates.cluster_bootstrap`` (events, 2,000 draws, seed 0).

    python scripts/shrinkage/nonsports_check.py [--db E:/priced-in-pc/pm.db]  -> eval/shrinkage/nonsports_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "posthoc"))
sys.path.insert(0, str(REPO / "scripts" / "shrinkage"))

from cv import N_FOLDS, boot, fit, folds, klv, load, predict  # noqa: E402
from g3_supply import eligible_by_stratum  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.shrinkage import SHRINK_CONFIGS, STRATA  # noqa: E402
from implied.forecaster.splits import SPLITS_V1, is_sports  # noqa: E402
from implied.forecaster.world import World  # noqa: E402

PM_DB_SHA256 = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
TASKS = REPO / "runs/tasks/train_v1_d32/train_masked.jsonl"
CHOSEN = ("logit", "base_rate", "per_stratum")
SPORTS_TITLE = re.compile(
    r"\b(nba|nfl|mlb|nhl|mls|wnba|ufc|mma|nascar|f1|formula 1|grand prix|premier league|champions league|europa league|"
    r"la liga|serie a|bundesliga|ligue 1|world cup|super bowl|world series|stanley cup|fifa|uefa|ncaa|march madness|"
    r"wimbledon|us open|french open|australian open|olympics?|ballon d'or|heisman|mvp|playoffs?|"
    r"championship|tournament|golf|tennis|boxing|cricket|esports?|dota|counter-strike|league of legends|"
    r"rookie of the year|cy young|vs\.?)\b", re.I)
CRYPTO = frozenset({"crypto", "bitcoin", "ethereum", "solana", "xrp", "dogecoin", "fdv", "token launch", "airdrops",
                    "pre-market", "crypto culture", "crypto legal", "crypto prices", "hyperliquid", "lighter",
                    "memecoins", "stablecoins", "price milestone"})
CULTURE = frozenset({"culture", "music", "awards", "movies", "box office", "the odyssey", "celebrities", "pop culture",
                     "tv", "entertainment"})


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tags_of(m) -> set:
    return {str(t).lower() for t in (m.raw or {}).get("tags", [])} | {(m.category or "").lower()}


def audit_sports(m) -> bool:
    return is_sports(m) or bool(SPORTS_TITLE.search(m.title or ""))


def share(flags, ev, strata=None) -> dict:
    flags = np.asarray(flags, bool)
    out = {"tasks": int(len(flags)), "sports_tasks": int(flags.sum()),
           "task_share": float(flags.mean()) if len(flags) else None}
    evs = defaultdict(bool)
    for f, e in zip(flags, ev):
        evs[e] |= bool(f)
    out.update(events=len(evs), sports_events=int(sum(evs.values())),
               event_share=float(np.mean(list(evs.values()))) if evs else None)
    if strata is not None:
        out["by_stratum"] = {s: share(flags[strata == s], [e for e, t in zip(ev, strata) if t == s]) for s in STRATA}
    return out


def delta_report(d: np.ndarray, ev: list, strata: np.ndarray, mask: np.ndarray) -> dict:
    ev = np.asarray(ev, dtype=object)
    out = {"overall": boot(d[mask], ev[mask])}
    for s in STRATA:
        m = mask & (strata == s)
        out[s] = boot(d[m], ev[m])
    m = mask & np.isin(strata, ["siblings", "hidden-event"])
    out["siblings+hidden-event"] = boot(d[m], ev[m])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="E:/priced-in-pc/pm.db")
    ap.add_argument("--skip-window", action="store_true", help="skip the train-window eligibility count (slow)")
    args = ap.parse_args()
    t0 = time.perf_counter()
    before = sha256(args.db)
    assert before == PM_DB_SHA256, before

    # ---- train table + OOF v1.2 (as g3_min_n.py) ----
    T = load("train")
    n = len(T["y"])
    fold = folds(T["event"])
    oof = np.empty(n)
    for k in range(N_FOLDS):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        oof[te] = predict(T, te, *CHOSEN, fit(T, tr, *CHOSEN))
    d_oof = klv(T["y"], T["q"]) - klv(T["y"], oof)
    ref = json.load(open(REPO / "eval/shrinkage/train_cv.json", encoding="utf-8"))
    assert abs(float(d_oof.mean()) - ref["train_breakdown_oof_chosen"]["overall"]["mean"]) < 1e-9
    d_ins = klv(T["y"], T["q"]) - klv(T["y"], np.array([r["q_v12"] for r in T["rows"]]))
    ev, strata = list(T["event"]), T["stratum"]

    # ---- markets (pm.db, read-only) ----
    store = MarketStore(args.db, readonly=True)
    w = World(store)
    by_id = {m.id: m for m in w.index.markets}
    target = {}
    for line in open(TASKS, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            target[r["task_id"]] = r["target_id"]
    assert set(target) == {r["task_id"] for r in T["rows"]}, "task file and table disagree"
    ms = [by_id[target[r["task_id"]]] for r in T["rows"]]
    reg = np.array([is_sports(m) for m in ms])
    aud = np.array([audit_sports(m) for m in ms])
    crypto = np.array([bool(tags_of(m) & CRYPTO) for m in ms])
    culture = np.array([bool(tags_of(m) & CULTURE) for m in ms])
    flagged = sorted({(m.id, m.title, m.category) for m, f in zip(ms, aud & ~reg) if f})
    print("title-audit matches not caught by the registered rule:", len(flagged))
    for x in flagged:
        print("  ", x)

    # ---- pm.db overall and train window (eligibility under the registered builder rules) ----
    all_ev = defaultdict(bool)
    for m in w.index.markets:
        all_ev[m.series or m.id] |= is_sports(m)
    pmdb = {"markets": len(by_id), "sports_markets": int(sum(is_sports(m) for m in w.index.markets)),
            "events": len(all_ev), "sports_events": int(sum(all_ev.values()))}
    # Check of the title audit on all of pm.db (every date; titles and tags only, no prices or outcomes):
    # recall on markets the registered rule calls sports, and title matches among markets it calls non-sports.
    reg_sp = [m for m in w.index.markets if is_sports(m)]
    miss = sorted({(m.series or m.id, m.title, m.category) for m in w.index.markets
                   if not is_sports(m) and SPORTS_TITLE.search(m.title or "")})
    pmdb["title_regex_recall_on_registered_sports"] = float(np.mean([bool(SPORTS_TITLE.search(m.title or ""))
                                                                     for m in reg_sp]))
    pmdb["title_matches_among_registered_non_sports"] = {"markets": len(miss),
                                                         "events": len({x[0] for x in miss}),
                                                         "examples": [list(x) for x in miss[:40]]}
    print("pm.db non-sports (registered) markets whose title matches:", len(miss))
    for x in miss[:40]:
        print("  ", x)
    window = None
    if not args.skip_window:
        train_split = next(s for s in SPLITS_V1 if s.name == "train")
        sp = [m for m in w.index.markets if is_sports(m)]
        ns = [m for m in w.index.markets if not is_sports(m)]
        e_sp, e_ns = eligible_by_stratum(w, sp, train_split), eligible_by_stratum(w, ns, train_split)
        print("train window eligible, sports:", e_sp.get("all"), "non-sports:", e_ns.get("all"), flush=True)
        window = {"sports": e_sp, "non_sports": e_ns,
                  "share_market_days": {k: e_sp.get(k, {}).get("market_days", 0)
                                        / max(1, e_sp.get(k, {}).get("market_days", 0)
                                              + e_ns.get(k, {}).get("market_days", 0))
                                        for k in ("all", "ladder", "siblings", "isolated")},
                  "note": "pre-hiding strata (hidden-event is a 25% whole-event draw from these at build time); "
                          "events counted separately per class, so a mixed event appears in both"}
    store.conn.close()

    # ---- base rates ----
    frozen = dict(SHRINK_CONFIGS["v1.2"].base_rates)
    def rates(mask):
        return {s: {"n": int((mask & (strata == s)).sum()),
                    "mean_y": float(T["y"][mask & (strata == s)].mean()) if (mask & (strata == s)).any() else None,
                    "frozen": frozen[s]} for s in STRATA}

    ns_reg, ns_aud = ~reg, ~aud
    core = ns_aud & ~crypto & ~culture
    out = {
        "label": "TRAIN ONLY, descriptive (D-48 scope check); nothing refit or changed",
        "rules": {"registered": "splits.is_sports: any tag or the category in splits.SPORTS",
                  "title_audit": "registered OR title matches " + SPORTS_TITLE.pattern,
                  "event": "an event is sports if any of its markets is",
                  "crypto_tags": sorted(CRYPTO), "culture_tags": sorted(CULTURE)},
        "pm_db": pmdb, "train_window_eligible": window,
        "train_tasks_sports_share": {"registered": share(reg, ev, strata), "title_audit": share(aud, ev, strata)},
        "title_audit_flagged_markets": [list(x) for x in flagged],
        "train_tasks_other_slices": {"crypto": share(crypto, ev, strata), "culture": share(culture, ev, strata)},
        "delta_v12_minus_v11": {
            "definition": "mean KL(v1.1) - KL(v1.2); positive = v1.2 better; 95% event-clustered bootstrap, seed 0",
            "oof": {"non_sports_registered": delta_report(d_oof, ev, strata, ns_reg),
                    "non_sports_title_audit": delta_report(d_oof, ev, strata, ns_aud),
                    "audit_flagged_only": delta_report(d_oof, ev, strata, aud & ~reg),
                    "non_sports_audit_excl_crypto_culture": delta_report(d_oof, ev, strata, core),
                    "crypto_only": delta_report(d_oof, ev, strata, crypto & ns_aud)},
            "in_sample_frozen": {"non_sports_registered": delta_report(d_ins, ev, strata, ns_reg),
                                 "non_sports_title_audit": delta_report(d_ins, ev, strata, ns_aud),
                                 "non_sports_audit_excl_crypto_culture": delta_report(d_ins, ev, strata, core)}},
        "base_rates": {"non_sports_registered": rates(ns_reg), "non_sports_title_audit": rates(ns_aud),
                       "non_sports_audit_excl_crypto_culture": rates(core)},
        "seeds": {"folds": 0, "bootstrap": 0},
    }
    after = sha256(args.db)
    assert after == PM_DB_SHA256, after
    out["pm_db_sha256"] = {"before": before, "after": after}
    out["seconds"] = time.perf_counter() - t0
    path = REPO / "eval/shrinkage/nonsports_check.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("pm_db", "train_tasks_sports_share", "train_tasks_other_slices")}, indent=1))
    print(json.dumps(out["delta_v12_minus_v11"], indent=1))
    print(json.dumps(out["base_rates"], indent=1))


if __name__ == "__main__":
    main()
