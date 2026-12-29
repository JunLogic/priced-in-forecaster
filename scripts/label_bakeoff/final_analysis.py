"""Phase B analysis on the final truth: primary metric (answer key vs not), leak rates for every labeller and union,
the adjudicator's overrules, family bias, label stability and the 400,000-pair projection.

    python scripts/label_bakeoff/final_analysis.py          # after adjudicate.py --merge and metrics.py --final

Writes ``eval/label_bakeoff/final_analysis.json`` and ``tables_final_extra.md``. No database is opened.

Definitions. *Leak 1* = share of true answer keys a method labels CLUE. *Leak 2* = share of true answer keys it labels
CLUE or UNRELATED (for rules and screen: leaves in). An invalid output is neither and is counted on its own.
*Contamination e* = share of answer keys among the pairs a clue-only task would keep: ``clue`` keeps pairs labelled
CLUE, ``not-key`` keeps everything not labelled an answer key. P(k) = 1 - (1 - e)^k assumes independent candidates.
A union says answer key if any member does; otherwise CLUE if any member says CLUE, otherwise UNRELATED.
"""

from __future__ import annotations

import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_common import ANSWER_KEY, LABELS, OUT, SAMPLE, read_json, write_json  # noqa: E402
from metrics import (BATCH, DISPLAY, LLMS, REFEREES, SCALE_PAIRS, accepted, class2, final_truth, kappa,  # noqa: E402
                     load_all, num, pc, provisional_truth, rate_with_bounds, read_adjudication, screen_flags, table,
                     truth_rows)

UNIONS = (("luna", "terra"), ("luna", "haiku"), ("luna", "sonnet"))
RULE_UNIONS = (("haiku",), ("luna",), ("sonnet",), ("terra",), ("luna", "haiku"), ("luna", "sonnet"), ("luna", "terra"), ("haiku", "terra"))
KS = (20, 10)
ROBUST = ("haiku", "sonnet", "luna", "terra", "rules∪haiku", "rules∪sonnet", "rules∪luna∪haiku", "rules∪luna∪sonnet",
          "rules∪luna∪terra", "rules∪haiku∪terra", "rules∪terra10", "rules∪luna10∪terra10",
          "rules∪haiku∪terra10")
WHO = {"opus": "referee A (Opus 5.5)", "sol": "referee B (GPT-6.2 Sol)"}
COLUMN = {"opus": "opus_label", "sol": "gpt_label"}


BATCHED = (("rules", "terra10"), ("rules", "luna10", "terra10"), ("rules", "haiku", "terra10"))


def union(labels: list) -> str:
    """The combined label of several labellers (``NONE`` from rules adds nothing)."""
    keys = [x for x in labels if x in ANSWER_KEY]
    if keys:
        return min(keys, key=LABELS.index)
    for x in ("CLUE", "UNRELATED", "NONE"):
        if x in labels:
            return x
    return "INVALID"


def methods(sample: dict, labels: dict, batch: dict | None = None) -> dict:
    """{name: {pair_id: label}} for rules, each LLM and referee, and the unions. Screens say only BOUND or NONE.
    ``batch`` holds the labels of the many-targets-per-call runs, used for the unions in ``BATCHED``."""
    ids = [p["pair_id"] for p in sample["pairs"]]
    out = {"rules": {p["pair_id"]: p["rules"]["label"] or "NONE" for p in sample["pairs"]}}
    flags = screen_flags(sample["pairs"])
    for s in ("r>=0.5", "r>=0.7", "EG-BH"):
        out[f"screen {s}"] = {i: "BOUND" if flags[s][i] else "NONE" for i in ids}
    for m in LLMS + REFEREES:
        out[m] = {i: labels[m][i]["label"] for i in ids}
    for u in UNIONS:
        out["∪".join(u)] = {i: union([out[m][i] for m in u]) for i in ids}
    for u in RULE_UNIONS:
        out["∪".join(("rules",) + u)] = {i: union([out[m][i] for m in ("rules",) + u]) for i in ids}
    for u in BATCHED:
        if batch and all(len(batch.get(m, {})) == len(ids) for m in u if m.endswith("0")):
            got = {m: {i: batch[m][i]["label"] for i in ids} if m.endswith("0") else out[m] for m in u}
            out["∪".join(u)] = {i: union([got[m][i] for m in u]) for i in ids}
    return out


def name_of(m: str) -> str:
    short = {"qwen4b": "Qwen 4B", "qwen9b": "Qwen 9B", "haiku": "Haiku", "sonnet": "Sonnet", "luna": "Luna",
             "terra": "Terra", "luna10": "Luna10", "terra10": "Terra10", "opus": "Opus (ref A)*", "sol": "Sol (ref B)*"}
    return "∪".join(short.get(x, x) for x in m.split("∪"))


def method_metrics(rows: list, said: dict) -> dict:
    pred = lambda r: said[r["pair_id"]]  # noqa: E731
    key = lambda r: r["truth"] in ANSWER_KEY  # noqa: E731
    flagged = lambda r: pred(r) in ANSWER_KEY  # noqa: E731
    kept = lambda r: pred(r) not in ANSWER_KEY and pred(r) != "INVALID"  # noqa: E731
    out = {"recall": rate_with_bounds(rows, flagged, key),
           "precision": rate_with_bounds(rows, key, flagged),
           "flagged": rate_with_bounds(rows, flagged, lambda r: True),
           "kappa2": kappa([class2(r["truth"]) for r in rows], [class2(pred(r)) for r in rows]),
           "leak1": rate_with_bounds(rows, lambda r: pred(r) == "CLUE", key),
           "leak2": rate_with_bounds(rows, kept, key),
           "invalid_keys": sum(key(r) and pred(r) == "INVALID" for r in rows),
           "invalid": sum(pred(r) == "INVALID" for r in rows),
           "e_clue": rate_with_bounds(rows, key, lambda r: pred(r) == "CLUE"),
           "e_not_key": rate_with_bounds(rows, key, kept),
           "clues_kept_as_clue": rate_with_bounds(rows, lambda r: pred(r) == "CLUE", lambda r: r["truth"] == "CLUE"),
           "non_keys_flagged": rate_with_bounds(rows, flagged, lambda r: not key(r)),
           "leaked": sorted(r["pair_id"] for r in rows if key(r) and kept(r))}
    return out


def at_least_one(e, k: int):
    return None if e is None else 1 - (1 - e) ** k


def contamination(m: dict) -> dict:
    """P(at least one answer key among k kept candidates) from the weighted and unweighted e and the 95% bounds."""
    out = {}
    for which in ("e_clue", "e_not_key"):
        r = m[which]
        if not r["n"]:
            continue
        w = r["w_slot"] or {}
        e = {"weighted": w.get("rate"), "unweighted": r["rate"], "weighted_ub95": w.get("ub95"),
             "unweighted_ub95": r["ub95"]}
        out[which] = {"e": e, "P": {str(k): {n: at_least_one(v, k) for n, v in e.items()} for k in KS}}
    return out


def zero_leak_sample_needed(p: float, k: int, conf: float = 0.95) -> int:
    """Kept pairs with no leak needed before the one-sided bound on P(k) drops to ``p``."""
    e = 1 - (1 - p) ** (1 / k)
    return math.ceil(math.log(1 - conf) / math.log(1 - e))


def cp_two_sided(k: int, n: int) -> list:
    from scipy.stats import beta

    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def overrules(adj: list, why: dict) -> dict:
    """Per referee: how often the adjudicator's label differs, strictly, with the "either" allowance, and on the
    answer-key class; split by the two patterns (EQUIVALENT on a mutually exclusive pair; CLUE on a weak link)."""
    acc = accepted(adj)
    exclusive = lambda r: why[r["pair_id"]] in ("exclusive-field", "complement")  # noqa: E731
    out = {}
    for ref, col in COLUMN.items():
        def count(rows):
            diff = [r for r in rows if r["ARJUN_LABEL"] != r[col]]
            return {"n": len(rows), "overruled": len(diff),
                    "overruled_with_either": sum(r[col] not in acc.get(r["pair_id"], ()) for r in diff),
                    "overruled_key_class": sum(class2(r["ARJUN_LABEL"]) != class2(r[col]) for r in rows),
                    "overruled_to": dict(Counter(r["ARJUN_LABEL"] for r in diff))}

        p1 = [r for r in adj if r[col] == "EQUIVALENT" and exclusive(r)]
        p2 = [r for r in adj if r[col] == "CLUE"]
        done = {r["pair_id"] for r in p1 + p2}
        out[ref] = {"all": count(adj), "disagreements": count([r for r in adj if r["spot_check"] == "0"]),
                    "spot_check": count([r for r in adj if r["spot_check"] == "1"]),
                    "said_EQUIVALENT_on_exclusive_pair": count(p1), "said_CLUE": count(p2),
                    "other_rows": count([r for r in adj if r["pair_id"] not in done]),
                    "mirror_said_BOUND_on_exclusive_pair": count([r for r in adj if r[col] == "BOUND" and exclusive(r)])}
    return out


def family_bias(rows: list, said: dict, adj: list) -> dict:
    """On pairs where Haiku, Terra or both are wrong against the final truth: how often the adjudicator had overruled
    each referee there, and which referee the contestant sided with."""
    by = {r["pair_id"]: r for r in adj}
    out = {}
    for metric, f in (("answer-key vs not", class2), ("4-class", lambda x: x)):
        def wrong(m, r):
            if metric == "4-class" and said[m][r["pair_id"]] in r.get("accept", ()):
                return False
            return f(said[m][r["pair_id"]]) != f(r["truth"])

        for who, ms in (("haiku", ("haiku",)), ("terra", ("terra",)), ("both", ("haiku", "terra"))):
            ids = [r["pair_id"] for r in rows if all(wrong(m, r) for m in ms)]
            sheet = [by[i] for i in ids if i in by]
            d = {"pairs_wrong": len(ids), "of_which_adjudicated": len(sheet)}
            for ref, col in COLUMN.items():
                d[f"{ref}_overruled"] = sum(f(r["ARJUN_LABEL"]) != f(r[col]) for r in sheet)
                for m in ms:
                    d[f"{m}_same_as_{ref}"] = sum(f(said[m][r["pair_id"]]) == f(r[col]) for r in sheet)
            out[f"{who} wrong, {metric}"] = d
    return out


def sides(said: dict, adj: list) -> dict:
    """On the referees' disagreements, whose label each labeller (and the adjudicator) matched."""
    dis = [r for r in adj if r["spot_check"] == "0"]
    cross = [r for r in dis if class2(r["opus_label"]) != class2(r["gpt_label"])]
    out = {}
    for m in ("adjudicator",) + LLMS:
        say = (lambda r: r["ARJUN_LABEL"]) if m == "adjudicator" else (lambda r, m=m: said[m][r["pair_id"]])
        out[m] = {}
        for name, rows, f in (("4-class", dis, lambda x: x), ("answer-key vs not", cross, class2)):
            a = sum(f(say(r)) == f(r["opus_label"]) for r in rows)
            b = sum(f(say(r)) == f(r["gpt_label"]) for r in rows)
            out[m][name] = {"n": len(rows), "with_opus": a, "with_sol": b, "neither": len(rows) - a - b}
    return out


def pipelines(res: dict, use: dict, batch: dict, universe: dict) -> dict:
    """Batch API cost and one-call-at-a-time hours for 400k pairs and for the train universe, with and without the
    rules pre-labelling (which removes the share of unique train pairs the rules call structural)."""
    keep = 1 - universe["b_rules_structural"] / universe["a_unique_pairs"]
    one = {m: (use[m]["projection_400k"]["batch_usd"], use[m]["projection_400k"]["sequential_hours"])
           for m in ("haiku", "luna", "sonnet", "terra")}
    for v in ("luna10", "terra10"):
        b = batch[v]
        one[v] = (b["tokens"]["batch_usd_400k"], b["wall_s"] / 500 * SCALE_PAIRS / 3600)
    plans = {"rules∪haiku": ("haiku",), "rules∪luna": ("luna",), "rules∪sonnet": ("sonnet",),
             "rules∪terra": ("terra",), "rules∪luna∪haiku": ("luna", "haiku"), "rules∪luna∪sonnet": ("luna", "sonnet"),
             "rules∪luna∪terra": ("luna", "terra"), "rules∪haiku∪terra": ("haiku", "terra"), "rules∪haiku∪terra10": ("haiku", "terra10"), "rules∪luna10∪terra10": ("luna10", "terra10"),
             "rules∪luna10": ("luna10",), "rules∪terra10": ("terra10",), "haiku": ("haiku",), "sonnet": ("sonnet",),
             "luna∪haiku": ("luna", "haiku"), "luna∪sonnet": ("luna", "sonnet"), "luna∪terra": ("luna", "terra")}
    out = {"share_left_after_rules": keep}
    for name, ms in plans.items():
        f = keep if name.startswith("rules") else 1.0
        usd, hours = sum(one[m][0] for m in ms) * f, sum(one[m][1] for m in ms) * f
        t = universe["a_unique_pairs"] / SCALE_PAIRS
        out[name] = {"usd_400k": usd, "hours_400k": hours, "usd_train": usd * t, "hours_train": hours * t}
    return out


def analyse(sample: dict, labels: dict, adj: list, batch: dict | None = None) -> dict:
    ids = [r["pair_id"] for r in adj]
    truth = final_truth(sample, labels, adj)
    acc = accepted(adj)
    rows = truth_rows(sample, truth, acc)
    first = dict(truth, **{r["pair_id"]: r["ARJUN_FIRST_LABEL"] for r in adj})
    first_rows = truth_rows(sample, first)
    said = methods(sample, labels, batch)
    why = {p["pair_id"]: p["rules"]["why"].split(":")[0] for p in sample["pairs"]}
    res = {"n_pairs": len(rows), "truth_by_label": dict(Counter(r["truth"] for r in rows)),
           "key_share": rate_with_bounds(rows, lambda r: r["truth"] in ANSWER_KEY, lambda r: True),
           "natural_mix": {x: rate_with_bounds(rows, lambda r, x=x: r["truth"] == x, lambda r: True)["w_slot"]["rate"]
                           for x in LABELS},
           "methods": {m: method_metrics(rows, s) for m, s in said.items()},
           "first_label_truth": {m: method_metrics(first_rows, s) for m, s in said.items()}}
    for m, v in res["methods"].items():
        v["contamination"] = contamination(v)
    res["no_filter"] = contamination(method_metrics(rows, {r["pair_id"]: "UNRELATED" for r in rows}))["e_not_key"]
    differ = [r for r in adj if r["ARJUN_LABEL"] != r["ARJUN_FIRST_LABEL"]]
    spot = [r for r in adj if r["spot_check"] == "1"]
    agreed = len(provisional_truth(sample, labels))
    res["first_vs_final"] = {
        "n": len(adj), "differ": len(differ),
        "differ_key_class": sum(class2(r["ARJUN_LABEL"]) != class2(r["ARJUN_FIRST_LABEL"]) for r in differ),
        "changes": {f"{a} -> {b}": n for (a, b), n in
                    sorted(Counter((r["ARJUN_FIRST_LABEL"], r["ARJUN_LABEL"]) for r in differ).items())}}
    res["spot_check"] = {"n": len(spot), "agreed_pairs": agreed, "unreviewed_agreed_pairs": agreed - len(spot)}
    for name, f in (("4-class", lambda x: x), ("answer-key vs not", class2)):
        changed = [r for r in spot if f(r["ARJUN_LABEL"]) != f(r["opus_label"])]
        k = len(changed)
        res["spot_check"][name] = {"changed": k, "ci95": cp_two_sided(k, len(spot)),
                                   "with_either": sum(r["opus_label"] not in acc.get(r["pair_id"], ()) for r in changed)}
    non_key = [r for r in spot if class2(r["opus_label"]) != "answer-key"]
    hidden = sum(class2(r["ARJUN_LABEL"]) == "answer-key" for r in non_key)
    res["spot_check"]["agreed non-key pairs that were answer keys"] = {"n": len(non_key), "k": hidden,
                                                                      "ci95": cp_two_sided(hidden, len(non_key))}
    res["either"] = {"rows": {i: {"label": next(r["ARJUN_LABEL"] for r in adj if r["pair_id"] == i), "accepts": list(a),
                                  "note": next(r["ARJUN_NOTE"] for r in adj if r["pair_id"] == i)}
                              for i, a in acc.items()},
                     "predictions_it_turns_correct": {
                         m: sum(said[m][r["pair_id"]] != truth[r["pair_id"]] and said[m][r["pair_id"]] in acc[r["pair_id"]]
                                for r in rows if r["pair_id"] in acc) for m in LLMS + REFEREES}}
    res["overrules"] = overrules(adj, why)
    res["family_bias"] = family_bias(rows, said, adj)
    res["sides"] = sides(said, adj)
    # the same pipelines against other truths: how much the ranking leans on one adjudicator or one referee family
    alone = {r: {i: x["label"] for i, x in labels[r].items() if x["label"] in LABELS} for r in REFEREES}
    truths = {"final": rows, "first labels": first_rows, "Opus alone": truth_rows(sample, alone["opus"]),
              "Sol alone": truth_rows(sample, alone["sol"])}
    res["robustness"] = {m: {name: rate_with_bounds(r, lambda x, m=m: said[m][x["pair_id"]] not in ANSWER_KEY
                                                    and said[m][x["pair_id"]] != "INVALID",
                                                    lambda x: x["truth"] in ANSWER_KEY)
                             for name, r in truths.items()} for m in ROBUST if m in said}
    res["adjudicated_ids"] = sorted(ids)
    res["zero_leak_pairs_needed"] = {f"P({k})<={p}": zero_leak_sample_needed(p, k) for k in KS for p in (0.05, 0.1)}
    return res


# ------------------------------------------------------------------ tables
def frac(r: dict, ub: bool = False) -> str:
    s = f"{r['k']}/{r['n']} = {pc(r['rate'])}"
    return s + f" (UB95 {pc(r['ub95'])})" if ub else s


def weighted(r: dict) -> str:
    return pc((r["w_slot"] or {}).get("rate"))


def render(res: dict, titles: dict) -> str:
    ms = res["methods"]
    out = [f"## FINAL: primary metric and leak rates ({res['n_pairs']} pairs; truth {res['truth_by_label']})\n",
           "\\* a referee is scored against truth it helped make.\n"]
    out.append(table(["method", "answer-key recall", "weighted", "boot 95%", "precision", "kappa (key vs not)",
                      "share flagged", "weighted"],
                     [[name_of(m), frac(v["recall"]), weighted(v["recall"]),
                       " to ".join(pc(x, 0) for x in v["recall"]["boot95"]), frac(v["precision"]), num(v["kappa2"]),
                       pc(v["flagged"]["rate"]), weighted(v["flagged"])] for m, v in ms.items()]))
    out.append("### Leak rates (denominator: true answer keys)\n\n" + table(
        ["method", "(1) keys labelled CLUE", "weighted", "(2) keys labelled CLUE or UNRELATED", "weighted",
         "keys with invalid output", "true clues kept as CLUE"],
        [[name_of(m), "n/a" if m == "rules" or m.startswith("screen") else frac(v["leak1"], True),
          "n/a" if m == "rules" or m.startswith("screen") else weighted(v["leak1"]), frac(v["leak2"], True),
          weighted(v["leak2"]), v["invalid_keys"], pc(v["clues_kept_as_clue"]["rate"])] for m, v in ms.items()]))
    for which, title in (("e_clue", "keep only pairs labelled CLUE"),
                         ("e_not_key", "keep everything not labelled an answer key")):
        rows = []
        for m, v in ms.items():
            c = v["contamination"].get(which)
            if not c:
                continue
            e, p20, p10 = c["e"], c["P"]["20"], c["P"]["10"]
            both = lambda d, a, b: f"{pc(d[a], 2)} ({pc(d[b], 1)})"  # noqa: E731
            rows.append([name_of(m), frac(v[which]), both(e, "weighted", "weighted_ub95"),
                         both(p20, "weighted", "weighted_ub95"), both(p10, "weighted", "weighted_ub95"),
                         both(p20, "unweighted", "unweighted_ub95"), both(p10, "unweighted", "unweighted_ub95")])
        out.append(f"### Contamination: {title}\n\n" + table(
            ["method", "keys among kept", "e weighted (UB95)", "P(20) weighted (UB95)", "P(10) weighted (UB95)",
             "P(20) unweighted (UB95)", "P(10) unweighted (UB95)"], rows))
    n = res["no_filter"]
    out.append(f"With no filter at all, e = {pc(n['e']['weighted'])} weighted: P(20) = {pc(n['P']['20']['weighted'])}, "
               f"P(10) = {pc(n['P']['10']['weighted'])}. Natural mix of the context (weighted): "
               + ", ".join(f"{k} {pc(v)}" for k, v in res["natural_mix"].items()) + ".\n")
    out.append("### Overrules\n")
    parts = ("all", "disagreements", "spot_check", "said_EQUIVALENT_on_exclusive_pair", "said_CLUE", "other_rows",
             "mirror_said_BOUND_on_exclusive_pair")
    out.append(table(["referee", "rows", "n", "overruled", "with \"either\"", "on answer-key class", "overruled to"],
                     [[WHO[r], p.replace("_", " "), v[p]["n"], f"{v[p]['overruled']} ({pc(v[p]['overruled'] / v[p]['n']) if v[p]['n'] else '–'})",
                       v[p]["overruled_with_either"], v[p]["overruled_key_class"],
                       ", ".join(f"{k} {c}" for k, c in v[p]["overruled_to"].items()) or "–"]
                      for r, v in res["overrules"].items() for p in parts]))
    s = res["spot_check"]
    out.append(f"### Spot check ({s['n']} random agreed pairs of {s['agreed_pairs']})\n\n" + table(
        ["metric", "changed", "95% CI (exact, two-sided)", "with \"either\""],
        [[k, f"{s[k]['changed']}/{s['n']}", " to ".join(pc(x) for x in s[k]["ci95"]), s[k]["with_either"]]
         for k in ("4-class", "answer-key vs not")]))
    h = s["agreed non-key pairs that were answer keys"]
    out.append(f"Agreed non-key pairs in the spot check that turned out to be answer keys: {h['k']}/{h['n']} (95% CI "
               + " to ".join(pc(x) for x in h["ci95"]) + ").\n")
    e = res["either"]
    allowed = table(["pair", "label", "accepts", "note"],
                    [[i, v["label"], " / ".join(v["accepts"]), v["note"]] for i, v in e["rows"].items()])
    turned = ", ".join(f"{DISPLAY[m]} {n}" for m, n in e["predictions_it_turns_correct"].items())
    out.append(f"### Rows with \"either\"\n\n{allowed}\nPredictions the allowance turns correct: {turned}.\n")
    f = res["first_vs_final"]
    out.append(f"### First label vs final label\n\n{f['differ']}/{f['n']} rows differ; {f['differ_key_class']} of them "
               "cross the answer-key line. " + "; ".join(f"{k}: {v}" for k, v in f["changes"].items()) + ".\n")
    out.append("### Sensitivity: truth from the FIRST labels\n\n" + table(
        ["method", "answer-key recall", "leak (1)", "leak (2)", "kappa (key vs not)"],
        [[name_of(m), frac(v["recall"]), "n/a" if m == "rules" or m.startswith("screen") else frac(v["leak1"]),
          frac(v["leak2"]), num(v["kappa2"])] for m, v in res["first_label_truth"].items()]))
    out.append("### Family bias: where Haiku or Terra disagree with the final truth\n\n" + table(
        ["subset", "pairs", "of which adjudicated", "Opus overruled there", "Sol overruled there",
         "contestant same as Opus / as Sol"],
        [[k, d["pairs_wrong"], d["of_which_adjudicated"], d["opus_overruled"], d["sol_overruled"],
          "; ".join(f"{m} {d[f'{m}_same_as_opus']} / {d[f'{m}_same_as_sol']}" for m in ("haiku", "terra")
                    if f"{m}_same_as_opus" in d)] for k, d in res["family_bias"].items()]))
    out.append("### Referee disagreements: whose label each matched (with Opus / with Sol / neither)\n\n" + table(
        ["labeller", "all 73, 4-class", "disputes on the answer-key line"],
        [[DISPLAY.get(m, m)] + [f"{v[k]['with_opus']} / {v[k]['with_sol']} / {v[k]['neither']} of {v[k]['n']}"
                                for k in ("4-class", "answer-key vs not")] for m, v in res["sides"].items()]))
    heads = list(next(iter(res["robustness"].values())))
    out.append("### Leak (2) under other truths (a referee alone favours its own family)\n\n" + table(
        ["pipeline"] + heads, [[name_of(m)] + [frac(v[h]) for h in heads] for m, v in res["robustness"].items()]))
    p = res["pipelines"]
    out.append(f"### Pipelines, Batch API (estimates; rules leave {pc(p['share_left_after_rules'])} of unique train "
               "pairs)\n\n" + table(
        ["pipeline", "400k pairs", "400k, one call at a time", "train universe (55,746)", "train, one call at a time"],
        [[name_of(k), f"${v['usd_400k']:,.0f}", f"{v['hours_400k']:,.0f} h", f"${v['usd_train']:,.2f}",
          f"{v['hours_train']:,.0f} h"] for k, v in p.items() if k != "share_left_after_rules"]))
    out.append("### Leaked answer keys (kept by the method)\n")
    for m in ("haiku", "sonnet", "luna", "terra", "luna∪haiku", "luna∪sonnet", "luna∪terra", "rules∪haiku",
              "rules∪luna∪haiku", "rules∪sonnet", "rules∪terra", "rules∪luna", "rules∪luna∪terra", "rules∪haiku∪terra",
              "rules∪terra10", "rules∪luna10∪terra10", "rules∪haiku∪terra10"):
        out.append(f"**{name_of(m)}** ({len(ms[m]['leaked'])}): "
                   + ("; ".join(f"{i} [{titles[i]}]" for i in ms[m]["leaked"]) or "none") + "\n")
    return "\n".join(out)


def main() -> None:
    sample = read_json(SAMPLE)
    labels, _ = load_all(sample) if "--from-checkpoints" in sys.argv else (read_json(os.path.join(OUT, "labels.json")), 0)
    adj, problems = read_adjudication(os.path.join(OUT, "adjudicate.csv"))
    if problems:
        sys.exit(f"{len(problems)} rows need a valid ARJUN_LABEL, e.g. {problems[:20]}")
    res = analyse(sample, labels, adj, read_json(os.path.join(OUT, "batch_labels.json")))
    final = read_json(os.path.join(OUT, "metrics_final.json"))
    res["pipelines"] = pipelines(res, read_json(os.path.join(OUT, "usage.json")), final["batch"],
                                 read_json(os.path.join(OUT, "pair_universe.json")))
    targets = {t["key"]: t["text"]["title"] for t in sample["targets"]}
    titles = {p["pair_id"]: f"{targets[p['target']]} / {p['text']['title']}" for p in sample["pairs"]}
    write_json(os.path.join(OUT, "final_analysis.json"), res)
    with open(os.path.join(OUT, "tables_final_extra.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(render(res, titles))
    print(f"final analysis written for {res['n_pairs']} pairs")


if __name__ == "__main__":
    main()
