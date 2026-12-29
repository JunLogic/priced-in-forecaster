"""Q1 (redundancy), Q2 (what the SFT data taught) and Q3 (how often copying is right). TRAIN ONLY, DESCRIPTIVE.

    .venv/Scripts/python scripts/audit/q1_q3.py        (after build_candidates.py and sft_audit.py)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import EVAL, RUNS, STRATA, V12_BASE, check_db, ci, kl_vec, out_json, rho_boot  # noqa: E402
from cand_matrix import Table, load_rows  # noqa: E402

import numpy as np  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.ladder import parse_key  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402

DAY = 86400
THEME = {  # manual map of the Polymarket event tag (task meta "category") to a coarse theme; unlisted -> "other"
    "politics": ["politics", "elections", "midterms", "president", "senate", "trump", "trump presidency", "trump cabinet",
                 "starmer", "uk", "uk elections", "alaska midterm", "california midterm", "texas midterm", "mississippi midterm",
                 "maine midterm", "kansas midterm", "michigan midterm", "florida midterm", "texas senate", "primary elections",
                 "main election", "us election", "french election", "colombia election", "south korea elections", "supreme court",
                 "taxes", "epstein", "economic policy", "elections", "france", "spain", "brazil", "mexico", "turkey", "serbia",
                 "united states", "la", "minnesota unrest", "mexico cartel war", "trump-machado", "trump-zelenskyy", "maduro", "cuba"],
    "geopolitics": ["iran", "geopolitics", "world", "israel", "ukraine", "middle east", "nato", "gaza", "syria", "putin", "shah",
                    "iran regime", "iran ceasefire", "us-iran", "reza pahlavi", "lebanon", "military strikes", "ukraine map",
                    "zelenskyy", "strait of hormuz", "china", "taiwan", "ethiopia", "nuclear", "strike"],
    "crypto": ["crypto", "fdv", "bitcoin", "ethereum", "airdrops", "token launch", "hyperliquid", "price milestone", "lighter",
               "crypto culture", "crypto legal", "pre-market", "parent for derivative", "hfc", "yearly", "fund",
               "rewards 20, 4.5, 50", "rewards 200, 4.5, 50 deprec", "20 (50) daily"],
    "finance/macro": ["finance", "economy", "fed", "fed rates", "fomc", "inflation", "oil", "gold", "s&p 500"],
    "tech/business": ["tech", "ai", "business", "ipo", "openai ipo", "tesla", "acquisitions"],
    "culture/science/other": ["culture", "music", "awards", "the odyssey", "aliens", "weather", "weather & science",
                              "climate & science", "pandemics", "earthquakes", "transit", "davos"],
}
THEME_OF = {t: th for th, ts in THEME.items() for t in ts}
SPORT_RE = re.compile(r"\b(nfl|nba|mlb|nhl|fifa|world cup|super bowl|wimbledon|premier league|ufc|stanley cup|champions league|"
                      r"playoffs?|grand slam|olympic|touchdown|la liga|serie a|bundesliga|formula 1|f1|masters tournament|"
                      r"vs\.?|v\.)\b", re.I)


def q1(T: Table, rows) -> dict:
    n = T.n
    ev = Counter(T.ev)
    sizes = np.array(sorted(ev.values()))
    top10 = ev.most_common(10)
    res = {"tasks": n, "events": len(ev),
           "tasks_per_event": {"min": int(sizes.min()), "p25": float(np.percentile(sizes, 25)), "median": float(np.median(sizes)),
                               "mean": float(sizes.mean()), "p75": float(np.percentile(sizes, 75)), "p90": float(np.percentile(sizes, 90)),
                               "max": int(sizes.max()), "m_eff": float((sizes ** 2).sum() / sizes.sum())},
           "top10_events": [{"event": e, "tasks": c, "share": c / n} for e, c in top10],
           "top10_share": sum(c for _, c in top10) / n,
           "events_with_ge_20_tasks_share_of_tasks": float(sum(s for s in sizes if s >= 20) / n)}
    tg = Counter(r["target_id"] for r in rows)
    res["target_markets"] = {"distinct": len(tg), "tasks_per_market_mean": n / len(tg), "max": max(tg.values()),
                             "share_tasks_on_markets_with_ge2_tasks": sum(c for c in tg.values() if c >= 2) / n}
    # effective sample size from the event-clustered bootstrap (design effect = (clustered / iid CI half-width)^2)
    def deff_of(d, ev_):
        r = rho_boot(d, ev_)
        return {"n": r["n"], "events": r["events"], "design_effect": r["design_effect"], "n_eff": r["n"] / r["design_effect"],
                "rho_boot": r["rho_boot"], "m_eff": r["m_eff"], "halfwidth_clustered": r["halfwidth_clustered"],
                "halfwidth_iid": r["halfwidth_iid"]}
    res["effective_sample_size"] = {"metric": "per-task KL of v1.2 (mean-KL estimate)"}
    for g in ("overall", *STRATA):
        m = np.ones(n, bool) if g == "overall" else (T.st == g)
        evg = [e for e, k in zip(T.ev, m) if k]
        res["effective_sample_size"][g] = deff_of(T.kl["v1.2"][m], evg)
    res["effective_sample_size"]["v1.1_overall"] = deff_of(T.kl["v1.1"], T.ev)
    res["effective_sample_size"]["y_overall"] = deff_of(T.y, T.ev)
    # near duplicates
    by_t = defaultdict(list)
    for i, r in enumerate(rows):
        by_t[r["target_id"]].append(r["as_of"])
    near_t = np.zeros(n, bool)
    for i, r in enumerate(rows):
        near_t[i] = any(abs(a - r["as_of"]) <= 7 * DAY for a in by_t[r["target_id"]] if a != r["as_of"] or by_t[r["target_id"]].count(a) > 1)
    ctxset = [frozenset(c["id"] for c in r["ctx"]) for r in rows]
    cs_cnt = Counter(ctxset)
    same_ctx = np.array([cs_cnt[s] > 1 for s in ctxset])
    by_e = defaultdict(list)
    for i, r in enumerate(rows):
        by_e[r["event"]].append(i)
    near_e = np.zeros(n, bool)
    for idx in by_e.values():
        for i in idx:
            near_e[i] = any(j != i and abs(rows[j]["as_of"] - rows[i]["as_of"]) <= 7 * DAY for j in idx)
    # same target AND identical context set within 7 days
    both = np.zeros(n, bool)
    for i, r in enumerate(rows):
        both[i] = any(j != i and abs(rows[j]["as_of"] - r["as_of"]) <= 7 * DAY and ctxset[j] == ctxset[i]
                      for j in by_e[r["event"]] if rows[j]["target_id"] == r["target_id"])
    tmpl = Counter()
    res["near_duplicates"] = {}
    for g in ("overall", *STRATA):
        m = np.ones(n, bool) if g == "overall" else (T.st == g)
        res["near_duplicates"][g] = {"n": int(m.sum()), "same_target_other_task_within_7d": float(near_t[m].mean()),
                                     "identical_context_market_set_as_another_task": float(same_ctx[m].mean()),
                                     "same_target_and_identical_context_within_7d": float(both[m].mean()),
                                     "same_event_other_task_within_7d": float(near_e[m].mean())}
    res["near_duplicates"]["note"] = ("same_target: another task with the same target market and |as_of diff| <= 7 d. "
                                      "identical_context: the k=20 visible market-id set equals that of another train task (any date). "
                                      "same_event: another task of the same event within 7 d.")
    return res


def mix(T: Table, rows, store) -> dict:
    mk = {m.id: m for m in store.all_markets()}  # metadata only
    n = T.n
    themes = [THEME_OF.get((r["category"] or "").lower(), "other") for r in rows]
    # tasks / events by theme
    ev_theme = {}
    for r, th in zip(rows, themes):
        ev_theme[r["event"]] = th
    tc, ec = Counter(themes), Counter(ev_theme.values())
    tmpl = Counter(parse_key(mk[r["target_id"]].title, mk[r["target_id"]].close_time, mk[r["target_id"]].open_time).template
                   for r in rows)
    ev_sports_tag = {r["event"] for r in rows if r["sports_target"]}
    sports_title = [r for r in rows if SPORT_RE.search(mk[r["target_id"]].title)]
    top_tmpl = tmpl.most_common(10)
    return {"method": ("theme = manual map of the Polymarket event tag (task meta 'category'; THEME in q1_q3.py); template = the "
                       "ladder-key title template (title with its date phrase and numbers replaced); sports = the registered "
                       "splits.is_sports tag filter on the target market, plus a keyword scan of target titles"),
            "themes_tasks": {k: {"tasks": v, "share": v / n} for k, v in tc.most_common()},
            "themes_events": {k: {"events": v, "share": v / len(ev_theme)} for k, v in ec.most_common()},
            "distinct_title_templates": len(tmpl), "top10_title_templates": [{"template": t[:90], "tasks": c, "share": c / n} for t, c in top_tmpl],
            "top10_templates_share_of_tasks": sum(c for _, c in top_tmpl) / n,
            "sports": {"is_sports_target_tasks": int(sum(r["sports_target"] for r in rows)), "is_sports_events": len(ev_sports_tag),
                       "sports_share_of_tasks": float(np.mean([r["sports_target"] for r in rows])),
                       "sports_share_of_events": len(ev_sports_tag) / len(ev_theme),
                       "keyword_scan_title_matches_tasks": len(sports_title),
                       "keyword_scan_examples": sorted({mk[r["target_id"]].title[:80] for r in sports_title})[:8]}}


def q2(T: Table) -> dict:
    sft = [json.loads(x) for x in open(RUNS / "sft_exec.jsonl", encoding="utf-8")]
    idx = {r["task_id"]: i for i, r in enumerate(T.rows)}
    ids = [s["task_id"] for s in sft]
    res = {"rows": len(sft), "distinct_tasks": len(set(ids)), "valid": int(sum(s["valid"] for s in sft)),
           "tasks_in_train": int(sum(i in idx for i in ids))}
    res["by_source"] = dict(Counter(s["source"] for s in sft))
    res["by_stratum"] = dict(Counter(s["stratum"] for s in sft))
    fam_tab = {}
    for g in ("all", *STRATA):
        sub = [s for s in sft if g == "all" or s["stratum"] == g]
        c = Counter(s["family"] for s in sub)
        single = sum(1 for s in sub if s["family"] != "prior" and s["n_inputs"] == 1)
        fam_tab[g] = {"n": len(sub), "family_share": {k: v / len(sub) for k, v in c.most_common()},
                      "copy_one_market_share": c["copy"] / len(sub),
                      "any_single_input_spec_share": single / len(sub),
                      "family_counts": dict(c.most_common()),
                      "by_source": {src: {"n": sum(1 for s in sub if s["source"] == src),
                                          "copy_share": (sum(1 for s in sub if s["source"] == src and s["family"] == "copy") /
                                                         max(1, sum(1 for s in sub if s["source"] == src)))}
                                    for src in sorted({s["source"] for s in sub})}}
    res["families"] = fam_tab
    # KL of the SFT target spec vs v1.2 and vs the stratum base-rate constant
    ii = np.array([idx[s["task_id"]] for s in sft])
    p = np.array([s["p"] for s in sft])
    y = T.y[ii]
    kl_s = kl_vec(y, p)
    kl_12, kl_b, kl_11, kl_0 = T.kl["v1.2"][ii], T.kl["base"][ii], T.kl["v1.1"][ii], T.kl["nearest"][ii]
    st = np.array([s["stratum"] for s in sft])
    evs = [T.ev[i] for i in ii]
    res["kl"] = {}
    for g in ("all", *STRATA):
        m = np.ones(len(sft), bool) if g == "all" else (st == g)
        e = [x for x, k in zip(evs, m) if k]
        res["kl"][g] = {"n": int(m.sum()), "events": len(set(e)),
                        "mean_kl": {"sft_target": float(kl_s[m].mean()), "v1.2": float(kl_12[m].mean()), "base_rate": float(kl_b[m].mean()),
                                    "v1.1": float(kl_11[m].mean()), "nearest": float(kl_0[m].mean())},
                        "mean_diff_sft_minus_v1.2": ci(kl_s[m] - kl_12[m], e),
                        "mean_diff_sft_minus_base": ci(kl_s[m] - kl_b[m], e),
                        "share_sft_worse_than_base": float((kl_s[m] > kl_b[m] + 1e-12).mean()),
                        "share_sft_worse_than_v1.2": float((kl_s[m] > kl_12[m] + 1e-12).mean())}
    # by source and family (descriptive)
    res["kl_by_source"] = {}
    for src in sorted({s["source"] for s in sft}):
        m = np.array([s["source"] == src for s in sft])
        res["kl_by_source"][src] = {"n": int(m.sum()), "mean_kl_sft": float(kl_s[m].mean()), "mean_kl_v1.2": float(kl_12[m].mean()),
                                    "mean_kl_base": float(kl_b[m].mean()), "share_worse_than_base": float((kl_s[m] > kl_b[m] + 1e-12).mean())}
    res["kl_by_family"] = {}
    for fam in sorted({s["family"] for s in sft}):
        m = np.array([s["family"] == fam for s in sft])
        res["kl_by_family"][fam] = {"n": int(m.sum()), "mean_kl_sft": float(kl_s[m].mean()), "mean_kl_v1.2": float(kl_12[m].mean()),
                                    "mean_kl_base": float(kl_b[m].mean()), "share_worse_than_base": float((kl_s[m] > kl_b[m] + 1e-12).mean())}
    return res


def q3(T: Table) -> dict:
    out = {}
    names = ("v1.1", "v1.2", "nearest", "base")
    K = np.stack([T.kl[k] for k in names], 1)
    ident = np.abs(T.p_m0 - T.p_m1) < 1e-12  # nearest and v1.1 are the same prediction
    for g in ("overall", *STRATA):
        m = np.ones(T.n, bool) if g == "overall" else (T.st == g)
        e = [x for x, k in zip(T.ev, m) if k]
        Kg = K[m]
        near = Kg[:, 2]
        others = Kg[:, [0, 1, 3]].min(1)
        win_tie = near <= others + 1e-12
        win_strict = near < others - 1e-12
        # lowest among those whose predictions differ from nearest (exclude v1.1 when it IS nearest)
        oth2 = np.where(ident[m][:, None], Kg[:, [1, 3]].min(1)[:, None], Kg[:, [0, 1, 3]].min(1)[:, None])[:, 0]
        win_vs_different = near < oth2 - 1e-12
        argmin = Kg.argmin(1)
        out[g] = {"n": int(m.sum()), "events": len(set(e)),
                  "mean_kl": {k: float(Kg[:, j].mean()) for j, k in enumerate(names)},
                  "share_nearest_lowest_incl_ties": float(win_tie.mean()), "share_nearest_strictly_lowest": float(win_strict.mean()),
                  "share_nearest_strictly_lowest_vs_different_predictions": float(win_vs_different.mean()),
                  "share_nearest_identical_to_v1.1": float(ident[m].mean()),
                  "share_lowest_by_method(first-min)": {k: float((argmin == j).mean()) for j, k in enumerate(names)},
                  "nearest_wins_ci_event_bootstrap(strict)": ci(win_strict.astype(float), e)}
    return out


def main() -> None:
    before = check_db()
    rows = load_rows()
    T = Table(rows)
    store = MarketStore(r"E:\priced-in-pc\pm.db", readonly=True)
    res = {"label": "TRAIN ONLY (6,000 tasks). DESCRIPTIVE.", "q1": q1(T, rows), "q1_mix": mix(T, rows, store), "q2": q2(T), "q3": q3(T)}
    res["pm_db_sha256_before"], res["pm_db_sha256_after"] = before, check_db()
    out_json(EVAL / "q1_q3.json", res)
    print(json.dumps({k: res[k] for k in ("q1", "q1_mix")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
