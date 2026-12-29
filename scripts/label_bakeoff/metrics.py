"""STEP 3 and 4: final labels, referee agreement, truth and every contestant's metrics.

    python scripts/label_bakeoff/metrics.py                 # PROVISIONAL: truth = pairs where both referees agree
    python scripts/label_bakeoff/metrics.py --final         # Phase B: Arjun's label where given, else agreed label
    python scripts/label_bakeoff/final_analysis.py          # Phase B: primary metric, leak rates, overrules, 400k

Reads the sample and the call checkpoints; writes ``labels.json``, ``usage.json``, ``metrics_<phase>.json`` and
``tables_<phase>.md`` under ``eval/label_bakeoff``. No database is opened and no price is read.

Definitions. *Answer key* = EQUIVALENT or BOUND. *Clue-mislabel rate* = among pairs a method labels CLUE, the share
whose truth is an answer key. Upper bounds are one-sided exact (Clopper-Pearson); the weighted version applies the
same beta quantile to the weighted rate with Kish's effective sample size, so it is approximate. Intervals marked
"boot" resample targets (the 4 pairs of one call), 2,000 draws, seed 0. An invalid output is never right.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_common import ANSWER_KEY, LABELS, OUT, RUN, SAMPLE, read_json, read_jsonl, write_json  # noqa: E402
from prompts import parse_reply  # noqa: E402
from run_batch import VARIANTS as BATCH_VARIANTS  # noqa: E402

LLMS = ("qwen4b", "qwen9b", "haiku", "sonnet", "luna", "terra")
REFEREES = ("opus", "sol")
DISPLAY = {"qwen4b": "Qwen3.5-4B (local)", "qwen9b": "Qwen3.5-9B (local)", "haiku": "Claude Haiku 5.5",
           "sonnet": "Claude Sonnet 5.5", "luna": "GPT-6 Luna", "terra": "GPT-6.1 Terra", "opus": "Claude Opus 5.5",
           "sol": "GPT-6.2 Sol"}
# USD per million tokens, Batch API, short-context tier; read 2026-12-03 from the two official pricing pages
# (platform.claude.com/docs/en/about-claude/pricing, developers.openai.com/api/docs/pricing).
BATCH = {"haiku": (0.05, 0.25), "sonnet": (1.0, 5.0), "opus": (2.0, 10.0), "luna": (0.05, 0.25),
         "terra": (0.5, 2.5), "sol": (1.0, 5.0)}
STANDARD = {k: (2 * i, 2 * o) for k, (i, o) in BATCH.items()}
SCREEN_RULES = ("r>=0.5", "r>=0.7", "r>=0.9", "EG-BH")
SCALE_PAIRS = 400_000
CLASS3 = ("answer-key", "clue", "unrelated")
BOOT_N, BOOT_SEED = 2000, 0


def class3(label: str) -> str:
    return "answer-key" if label in ANSWER_KEY else label.lower() if label in ("CLUE", "UNRELATED") else label


# ------------------------------------------------------------------ labels from checkpoints
def final_labels(sample: dict, records: list) -> dict:
    """{pair_id: {label, confidence, reason}} for every finished target. Two unparsed replies -> INVALID."""
    by_target = defaultdict(list)
    for r in records:
        by_target[r["target"]].append(r)
    out = {}
    for p in sample["pairs"]:
        rs = by_target.get(p["target"], [])
        ok = [r for r in rs if r["status"] == "ok"]
        if ok:
            e = ok[-1]["labels"][str(p["pos"])] if str(p["pos"]) in ok[-1]["labels"] else ok[-1]["labels"][p["pos"]]
            out[p["pair_id"]] = {"label": e["label"], "confidence": e["confidence"], "reason": e["reason"]}
        elif sum(r["status"] == "malformed" for r in rs) >= 2:
            out[p["pair_id"]] = {"label": "INVALID", "confidence": None, "reason": ""}
    return out


def repaired_labels(sample: dict, records: list) -> dict:
    """Sensitivity only: INVALID calls re-parsed from their first reply with missing closing brackets added."""
    out = final_labels(sample, records)
    size = Counter(p["target"] for p in sample["pairs"])
    for p in sample["pairs"]:
        if out.get(p["pair_id"], {}).get("label") == "INVALID":
            first = next(r for r in records if r["target"] == p["target"] and r["status"] == "malformed")
            got, _ = parse_reply(first["reply"], size[p["target"]], repair=True)
            if p["pos"] in got:
                out[p["pair_id"]] = got[p["pos"]]
    return out


def load_all(sample: dict, run_dir: str = RUN) -> tuple[dict, dict]:
    labels, records = {}, {}
    for name in LLMS + REFEREES:
        records[name] = read_jsonl(os.path.join(run_dir, f"calls_{name}.jsonl"))
        labels[name] = final_labels(sample, records[name])
    return labels, records


# ------------------------------------------------------------------ statistics
def cp_upper(k: float, n: float, conf: float):
    from scipy.stats import beta

    if n <= 0:
        return None
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def kappa(a: list, b: list):
    if not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in ca) / n**2
    return None if pe >= 1 else float((po - pe) / (1 - pe))


def class2(label: str) -> str:
    """The primary metric's two classes. A rules ``NONE`` is a pair left in, so "other"; an invalid output matches
    nothing."""
    return "answer-key" if label in ANSWER_KEY else "INVALID" if label == "INVALID" else "other"


def ratio(rows: list, num, den, weight: str | None = None):
    w = [r[weight] if weight else 1.0 for r in rows]
    d = sum(wi for wi, r in zip(w, rows) if den(r))
    return float(sum(wi for wi, r in zip(w, rows) if den(r) and num(r)) / d) if d else None


def boot_ci(rows: list, num, den, weight: str | None = None):
    groups = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        if den(r):
            w = r[weight] if weight else 1.0
            groups[r["target"]][0] += w * bool(num(r))
            groups[r["target"]][1] += w
    # every target in the truth set is a cluster, including those with nothing in the denominator
    keys = sorted({r["target"] for r in rows})
    if not groups:
        return None
    m = np.array([groups.get(k, [0.0, 0.0]) for k in keys])
    rng = np.random.default_rng(BOOT_SEED)
    s = m[rng.integers(len(keys), size=(BOOT_N, len(keys)))].sum(axis=1)
    v = s[:, 0][s[:, 1] > 0] / s[:, 1][s[:, 1] > 0]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def rate_with_bounds(rows: list, num, den) -> dict:
    """A proportion among ``den`` rows: unweighted (exact bounds), slot-weighted, task-weighted, boot CI."""
    sel = [r for r in rows if den(r)]
    n, k = len(sel), sum(bool(num(r)) for r in sel)
    out = {"k": k, "n": n, "rate": k / n if n else None, "ub95": cp_upper(k, n, 0.95), "ub99": cp_upper(k, n, 0.99),
           "boot95": boot_ci(rows, num, den)}
    for wname in ("w_slot", "w_task"):
        p = ratio(rows, num, den, wname)
        if p is None:
            out[wname] = None
            continue
        w = np.array([r[wname] for r in sel])
        ne = float(w.sum() ** 2 / (w**2).sum())
        out[wname] = {"rate": p, "n_eff": ne, "ub95": cp_upper(p * ne, ne, 0.95), "ub99": cp_upper(p * ne, ne, 0.99),
                      "boot95": boot_ci(rows, num, den, wname)}
    return out


def is_key(r) -> bool:
    return r["truth"] in ANSWER_KEY


def flag_metrics(rows: list, flag) -> dict:
    """A binary answer-key screen: recall, share flagged, precision, contamination left among the unflagged."""
    return {"recall": rate_with_bounds(rows, flag, is_key),
            "share_flagged": rate_with_bounds(rows, flag, lambda r: True),
            "precision": rate_with_bounds(rows, is_key, flag),
            "left_in_unflagged": rate_with_bounds(rows, is_key, lambda r: not flag(r))}


def label_metrics(rows: list, pred) -> dict:
    """4x4 and 3-class confusion, clue-mislabel rate, answer-key recall, kappa and invalid share. A row may carry
    ``accept``, two labels the adjudicator takes as equally right: a prediction among them counts as correct."""
    rows = [{**r, "truth": x} if (x := pred(r)) in r.get("accept", ()) else r for r in rows]
    cols = list(LABELS) + sorted({pred(r) for r in rows} - set(LABELS))
    conf4 = {t: {c: sum(r["truth"] == t and pred(r) == c for r in rows) for c in cols} for t in LABELS}
    cols3 = list(CLASS3) + [c for c in cols if c not in LABELS]
    conf3 = {t: {c: sum(class3(r["truth"]) == t and class3(pred(r)) == c for r in rows) for c in cols3}
             for t in CLASS3}
    return {"n": len(rows), "confusion4": conf4, "confusion3": conf3,
            "clue_mislabel": rate_with_bounds(rows, is_key, lambda r: pred(r) == "CLUE"),
            "key_recall": rate_with_bounds(rows, lambda r: pred(r) in ANSWER_KEY, is_key),
            "share_clue": rate_with_bounds(rows, lambda r: pred(r) == "CLUE", lambda r: True),
            "clue_recall": rate_with_bounds(rows, lambda r: pred(r) == "CLUE", lambda r: r["truth"] == "CLUE"),
            "accuracy4": ratio(rows, lambda r: pred(r) == r["truth"], lambda r: True),
            "kappa4": kappa([r["truth"] for r in rows], [pred(r) for r in rows]),
            "kappa3": kappa([class3(r["truth"]) for r in rows], [class3(pred(r)) for r in rows]),
            "kappa2": kappa([class2(r["truth"]) for r in rows], [class2(pred(r)) for r in rows]),
            "invalid": sum(pred(r) == "INVALID" for r in rows)}


def bh(pvals: list, q: float = 0.05) -> list:
    """Benjamini-Hochberg rejections; ``None`` entries are not tested and never rejected."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    out = [False] * len(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    k = max((rank for rank, i in enumerate(order, 1) if pvals[i] <= q * rank / len(order)), default=0)
    for i in order[:k]:
        out[i] = True
    return out


def screen_flags(pairs: list) -> dict:
    """{rule: {pair_id: bool}} plus coverage flags. A pair without data is never flagged."""
    out = {}
    for t in (0.5, 0.7, 0.9):
        for kind, keys in (("r", ("pearson", "spearman")), ("pearson", ("pearson",)), ("spearman", ("spearman",))):
            out[f"{kind}>={t}"] = {p["pair_id"]: any(p["screen"][k] is not None and abs(p["screen"][k]) >= t
                                                      for k in keys) for p in pairs}
    for name, key in (("EG-BH", "eg_p"), ("pearson-BH", "pearson_p"), ("spearman-BH", "spearman_p")):
        flags = bh([p["screen"][key] for p in pairs])
        out[name] = {p["pair_id"]: f for p, f in zip(pairs, flags)}
    return out


# ------------------------------------------------------------------ truth
def referee_agreement(sample: dict, labels: dict) -> dict:
    ids = [p["pair_id"] for p in sample["pairs"] if all(p["pair_id"] in labels[r] for r in REFEREES)]
    a, b = [labels["opus"][i]["label"] for i in ids], [labels["sol"][i]["label"] for i in ids]
    cols = list(LABELS) + ["INVALID"]
    table = {x: {y: sum(i == x and j == y for i, j in zip(a, b)) for y in cols} for x in cols}
    return {"n_both": len(ids), "agree4": sum(x == y and x != "INVALID" for x, y in zip(a, b)),
            "agree3": sum(class3(x) == class3(y) and x != "INVALID" for x, y in zip(a, b)),
            "kappa4": kappa(a, b), "kappa3": kappa([class3(x) for x in a], [class3(y) for y in b]),
            "table_opus_rows_gpt_cols": table,
            "disagree_by_opus_class": {x: sum(table[x][y] for y in cols if y != x) for x in cols},
            "disagree_by_gpt_class": {y: sum(table[x][y] for x in cols if y != x) for y in cols}}


def referee_mode(sample: dict, labels: dict) -> str:
    n = len(sample["pairs"])
    return "two-referee" if len(labels["sol"]) == n and len(labels["opus"]) == n else "opus-only"


def provisional_truth(sample: dict, labels: dict) -> dict:
    mode = referee_mode(sample, labels)
    out = {}
    for p in sample["pairs"]:
        o = labels["opus"].get(p["pair_id"], {}).get("label")
        s = labels["sol"].get(p["pair_id"], {}).get("label")
        if o in LABELS and (mode == "opus-only" or o == s):
            out[p["pair_id"]] = o
    return out


def read_adjudication(path: str) -> tuple[list, list]:
    """(rows, problems). Every row needs ARJUN_LABEL in the four labels."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc, newline="") as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    problems = []
    for r in rows:
        v = (r.get("ARJUN_LABEL") or "").strip().upper()
        if v not in LABELS:
            problems.append((r.get("pair_id"), r.get("ARJUN_LABEL") or "(blank)"))
        r["ARJUN_LABEL"] = v
    return rows, problems


def final_truth(sample: dict, labels: dict, adjudicated: list) -> dict:
    truth = provisional_truth(sample, labels)
    truth.update({r["pair_id"]: r["ARJUN_LABEL"] for r in adjudicated})
    return truth


def accepted(adjudicated: list) -> dict:
    """{pair_id: the two labels accepted} for rows whose note contains "either": CLUE and UNRELATED, or EQUIVALENT
    and BOUND, whichever pair holds the adjudicator's label. The answer-key class never changes."""
    return {r["pair_id"]: (ANSWER_KEY if r["ARJUN_LABEL"] in ANSWER_KEY else ("CLUE", "UNRELATED"))
            for r in adjudicated if "either" in (r.get("ARJUN_NOTE") or "").lower()}


def truth_rows(sample: dict, truth: dict, accept: dict | None = None) -> list:
    accept = accept or {}
    return [{**p, "truth": truth[p["pair_id"]], **({"accept": accept[p["pair_id"]]} if p["pair_id"] in accept else {})}
            for p in sample["pairs"] if p["pair_id"] in truth]


# ------------------------------------------------------------------ usage and projection
def usage(records: dict, calib: dict, run_dir: str = RUN) -> dict:
    """Per labeller: calls, wall time, tokens, API-price cost of what ran, and the 400k-pair projection."""
    out = {}
    for name, rs in records.items():
        if not rs:
            continue
        calls = [r for r in rs if r["status"] in ("ok", "malformed")]
        done = len({r["target"] for r in calls})
        u = {"attempts": len(rs), "answered_calls": len(calls), "targets": done,
             "status": dict(Counter(r["status"] for r in rs)), "wall_s": sum(r.get("wall_s", 0) for r in rs),
             "wall_per_call_s": float(np.mean([r["wall_s"] for r in calls])) if calls else None,
             "wall_median_s": float(np.median([r["wall_s"] for r in calls if not r.get("replayed")])) if calls else None,
             "replayed_retries": sum(bool(r.get("replayed")) for r in rs),
             "models_reported": sorted({m for r in calls for m in (r.get("models_reported") or
                                        [(r.get("header") or {}).get("model") or r.get("model")])})}
        if name in ("haiku", "sonnet", "opus"):
            tin = [r["tokens"]["input"] + r["tokens"]["cache_write"] + r["tokens"]["cache_read"] for r in calls]
            tout = [r["tokens"]["output"] for r in calls]
            u.update(tokens_in=sum(tin), tokens_out=sum(tout), reasoning=sum(r["tokens"]["reasoning"] for r in calls),
                     cli_list_cost_usd=sum(r.get("cost_usd_cli") or 0 for r in rs), tokens_basis="reported per call")
            over = calib.get(name, {}).get("overhead_in", 0)
            api_in, api_out = float(np.mean(tin)) - over, float(np.mean(tout))
        elif name in ("luna", "terra", "sol"):
            u["tokens_total_cli"] = sum((r["tokens"].get("total") or 0) for r in calls)
            u["tool_lines"] = sum(r.get("tool_lines", 0) for r in calls)
            c = calib.get(name)
            if not c:
                out[name] = u
                continue
            api_in = float(np.mean([c["in_per_char"] * r["prompt_chars"] for r in calls]))
            api_out = c["out_per_call"]
            u.update(tokens_in=int(api_in * len(calls)), tokens_out=int(api_out * len(calls)),
                     tokens_basis=f"ESTIMATE from {c['n']} calibration calls with --json")
        else:
            ran = [r for r in calls if not r.get("replayed")]
            u.update(tokens_in=sum(r["tokens"]["input"] for r in ran),
                     tokens_out=sum(r["tokens"]["output"] for r in ran), tokens_basis="counted locally",
                     peak_alloc_gb=max(r.get("peak_alloc_gb", 0) for r in calls),
                     hit_max_new=sum(r.get("hit_max_new", False) for r in calls))
            api_in = api_out = None
        pairs_per_call = 4
        n_calls = SCALE_PAIRS / pairs_per_call
        per_call = len(rs) / done if done else 1.0  # retries
        u["projection_400k"] = {"calls": int(n_calls * per_call),
                                "sequential_hours": u["wall_per_call_s"] * n_calls * per_call / 3600 if calls else None}
        if api_in is not None:
            for label, price in (("batch_usd", BATCH[name]), ("standard_usd", STANDARD[name])):
                u["projection_400k"][label] = n_calls * per_call * (api_in * price[0] + api_out * price[1]) / 1e6
            u["projection_400k"].update(api_in_per_call=api_in, api_out_per_call=api_out)
            u["sample_cost_standard_api_usd"] = len(rs) * (api_in * STANDARD[name][0] + api_out * STANDARD[name][1]) / 1e6
        out[name] = u
    return out


# ------------------------------------------------------------------ everything
def evaluate(sample: dict, labels: dict, truth: dict, accept: dict | None = None, best_by: str = "kappa3") -> dict:
    n_all = len(sample["pairs"])
    rows = truth_rows(sample, truth, accept)
    flags = screen_flags(sample["pairs"])
    res = {"n_pairs": n_all, "n_truth": len(rows), "truth_by_label": dict(Counter(r["truth"] for r in rows)),
           "truth_key_share": rate_with_bounds(rows, is_key, lambda r: True)}
    res["coverage"] = {k: sum(p["screen"][v] is not None for p in sample["pairs"]) / n_all
                       for k, v in (("correlation", "pearson"), ("engle_granger", "eg_p"))}
    rules_pred = lambda r: r["rules"]["label"] or "NONE"  # noqa: E731
    res["rules"] = {**label_metrics(rows, rules_pred),
                    "flag": flag_metrics(rows, lambda r: r["rules"]["label"] in ANSWER_KEY),
                    "flag_cross_event_variant": flag_metrics(rows, lambda r: r["rules_cross"]["label"] in ANSWER_KEY),
                    "labelled_share_all_pairs": sum(p["rules"]["label"] is not None for p in sample["pairs"]) / n_all,
                    "by_reason_all_pairs": dict(Counter(p["rules"]["why"].split(":")[0] for p in sample["pairs"]))}
    res["screen"] = {}
    for rule, f in flags.items():
        key = "eg_p" if rule == "EG-BH" else "pearson"
        covered = [r for r in rows if r["screen"][key] is not None]
        res["screen"][rule] = {**flag_metrics(rows, lambda r: f[r["pair_id"]]),
                               "flagged_all_pairs": sum(f.values()),
                               "covered_only": flag_metrics(covered, lambda r: f[r["pair_id"]])}
    res["llm"] = {}
    done = [m for m in LLMS + REFEREES if len(labels.get(m, {})) == n_all]
    res["incomplete"] = {m: len(labels.get(m, {})) for m in LLMS + REFEREES if m not in done}
    for m in done:
        res["llm"][m] = label_metrics(rows, lambda r: labels[m][r["pair_id"]]["label"])
        res["llm"][m]["invalid_all_pairs"] = sum(v["label"] == "INVALID" for v in labels[m].values())
    contestants = [m for m in done if m in LLMS]
    res["combos"] = {}
    for s in SCREEN_RULES:
        res["combos"][f"rules+screen[{s}]"] = flag_metrics(
            rows, lambda r: r["rules"]["label"] in ANSWER_KEY or flags[s][r["pair_id"]])
    if contestants:
        best = max(contestants, key=lambda m: res["llm"][m][best_by] or -1)
        res.update(best_llm=best, best_llm_by=best_by)

        def combined(r, m, s=None):
            lab = labels[m][r["pair_id"]]["label"]
            if r["rules"]["label"] in ANSWER_KEY and lab not in ANSWER_KEY:
                lab = r["rules"]["label"]
            if s and flags[s][r["pair_id"]] and lab not in ANSWER_KEY:
                lab = "BOUND"  # the screen only says "answer key"
            return lab

        for m in contestants:
            res["combos"][f"rules+{m}"] = label_metrics(rows, lambda r: combined(r, m))
        for s in SCREEN_RULES:
            res["combos"][f"rules+screen[{s}]+{best}"] = label_metrics(rows, lambda r: combined(r, best, s))
    return res


def sensitivity(sample: dict, labels: dict, models: list) -> dict:
    """The same LLM and rules numbers on all pairs under three other truths. The agreed-pair truth drops every pair
    the referees dispute; these do not. A referee scored against itself is trivially perfect and is left out."""
    ids = [p["pair_id"] for p in sample["pairs"]
           if all(labels[r].get(p["pair_id"], {}).get("label") in LABELS for r in REFEREES)]
    said = {r: {i: labels[r][i]["label"] for i in ids} for r in REFEREES}
    truths = {"Opus 5.5 alone": said["opus"], "GPT-6.2 Sol alone": said["sol"],
              "stronger of the two referee labels": {i: min(said["opus"][i], said["sol"][i], key=LABELS.index)
                                                     for i in ids}}
    own = {"Opus 5.5 alone": "opus", "GPT-6.2 Sol alone": "sol"}
    out = {}
    for name, truth in truths.items():
        rows = [{**p, "truth": truth[p["pair_id"]]} for p in sample["pairs"] if p["pair_id"] in truth]
        out[name] = {m: label_metrics(rows, lambda r: labels[m][r["pair_id"]]["label"])
                     for m in models if m != own.get(name)}
        out[name]["rules"] = label_metrics(rows, lambda r: r["rules"]["label"] or "NONE")
    return out


# ------------------------------------------------------------------ batch test
def batch_labels(sample: dict, records: list) -> dict:
    """{pair_id: label entry} for finished batches: the last answered attempt, missing pairs INVALID."""
    by_batch = defaultdict(list)
    for r in records:
        if r["status"] in ("ok", "malformed"):
            by_batch[r["batch"]].append(r)
    out = {}
    for rs in by_batch.values():
        if rs[-1]["status"] == "ok" or len(rs) >= 2:
            for i in rs[-1]["pair_ids"]:
                out[i] = rs[-1]["labels"].get(i, {"label": "INVALID", "confidence": None, "reason": ""})
    return out


def batch_results(sample: dict, labels: dict, truth: dict, calib: dict, run_dir: str = RUN,
                  accept: dict | None = None) -> dict:
    """Quality, tokens and agreement with the unbatched run for each batch variant that has records."""
    out = {}
    n_pairs = len(sample["pairs"])
    stronger = {p["pair_id"]: min((labels[r][p["pair_id"]]["label"] for r in REFEREES), key=LABELS.index)
                for p in sample["pairs"]
                if all(labels[r].get(p["pair_id"], {}).get("label") in LABELS for r in REFEREES)}
    rows = truth_rows(sample, truth, accept)
    srows = [{**p, "truth": stronger[p["pair_id"]]} for p in sample["pairs"] if p["pair_id"] in stronger]
    for v, (base, size, reasons) in BATCH_VARIANTS.items():
        rs = read_jsonl(os.path.join(run_dir, f"batch_{v}.jsonl"))
        got = batch_labels(sample, rs)
        if not got:
            continue
        res = {"base": base, "targets_per_call": size, "reasons": reasons, "pairs_done": len(got),
               "attempts": len(rs), "status": dict(Counter(r["status"] for r in rs)),
               "wall_s": sum(r.get("wall_s", 0) for r in rs),
               "headers": [r["header"] for r in rs if r.get("header")],
               "tool_lines": sum(r.get("tool_lines", 0) for r in rs)}
        if len(got) == n_pairs:
            pred = lambda r: got[r["pair_id"]]["label"]  # noqa: E731
            res["invalid"] = sum(x["label"] == "INVALID" for x in got.values())
            res["vs_truth"] = label_metrics(rows, pred)
            res["vs_stronger_referee"] = label_metrics(srows, pred)
            ids = [p["pair_id"] for p in sample["pairs"] if p["pair_id"] in labels[base]]
            a, b = [got[i]["label"] for i in ids], [labels[base][i]["label"] for i in ids]
            res["vs_unbatched"] = {
                "n": len(ids), "agree4": sum(x == y for x, y in zip(a, b)),
                "agree3": sum(class3(x) == class3(y) for x, y in zip(a, b)),
                "kappa4": kappa(a, b), "kappa3": kappa([class3(x) for x in a], [class3(y) for y in b]),
                "keys_lost": sum(y in ANSWER_KEY and x not in ANSWER_KEY for x, y in zip(a, b)),
                "keys_gained": sum(x in ANSWER_KEY and y not in ANSWER_KEY for x, y in zip(a, b))}
        split = [r for r in rs if r.get("usage")]
        c = calib.get(base)
        if split and c:
            pairs = sum(len(r["pair_ids"]) for r in split)
            tot = lambda k: sum(r["usage"].get(k, 0) for r in split)  # noqa: E731
            t_in, t_out = tot("input_tokens"), tot("output_tokens")
            api_in = (t_in - c["overhead_in"] * len(split)) / pairs
            res["tokens"] = {"calls_measured": len(split), "pairs_measured": pairs,
                             "cli_in_per_pair": t_in / pairs, "cli_cached_per_pair": tot("cached_input_tokens") / pairs,
                             "out_per_pair": t_out / pairs, "reasoning_per_pair": tot("reasoning_output_tokens") / pairs,
                             "api_in_per_pair": api_in,
                             "batch_usd_400k": SCALE_PAIRS * (api_in * BATCH[base][0] + t_out / pairs * BATCH[base][1]) / 1e6}
        res["plain_totals"] = [r["tokens"]["total"] for r in rs if r.get("mode") == "plain" and r.get("tokens")]
        out[v] = res
    # the unbatched runs in the same units, from the --json calibration calls
    for base in sorted({v["base"] for v in out.values()}):
        c = calib.get(base)
        if c:
            u = c["raw_usage"][1:]
            t_in = sum(x["input_tokens"] for x in u) / len(u)
            api_in, t_out = (t_in - c["overhead_in"]) / 4, c["out_per_call"] / 4
            out[f"{base}1"] = {"base": base, "targets_per_call": 1, "reasons": True, "tokens": {
                "calls_measured": len(u), "pairs_measured": 4 * len(u), "cli_in_per_pair": t_in / 4,
                "cli_cached_per_pair": c["cached_per_call"] / 4, "out_per_pair": t_out,
                "reasoning_per_pair": c["reasoning_per_call"] / 4, "api_in_per_pair": api_in,
                "batch_usd_400k": SCALE_PAIRS * (api_in * BATCH[base][0] + t_out * BATCH[base][1]) / 1e6},
                "invalid": sum(x["label"] == "INVALID" for x in labels[base].values()),
                "vs_truth": label_metrics(rows, lambda r: labels[base][r["pair_id"]]["label"]),
                "vs_stronger_referee": label_metrics(srows, lambda r: labels[base][r["pair_id"]]["label"])}
    return out


def render_batch(batch: dict) -> str:
    head = ["variant", "targets / call", "reason field", "CLI input tokens / pair", "API input / pair (overhead removed)",
            "output / pair", "400k pairs, Batch API (est.)", "invalid", "clue-mislabel vs truth", "recall vs truth",
            "clue-mislabel vs stronger referee", "recall vs stronger referee", "agrees with unbatched (4 / 3 class)",
            "keys lost / gained vs unbatched"]
    rows = []
    for name in sorted(batch, key=lambda k: (batch[k]["base"], batch[k]["targets_per_call"], not batch[k]["reasons"])):
        b = batch[name]
        t = b.get("tokens", {})
        n = lambda k, d=0: "–" if k not in t else f"{t[k]:,.{d}f}"  # noqa: E731

        def q(key, m):
            if key not in b:
                return "–"
            x = b[key][m]
            return f"{x['k']}/{x['n']} = {pc(x['rate'])}"

        a = b.get("vs_unbatched")
        rows.append([name, b["targets_per_call"], "yes" if b["reasons"] else "no", n("cli_in_per_pair"),
                     n("api_in_per_pair"), n("out_per_pair", 1),
                     "–" if "batch_usd_400k" not in t else f"${t['batch_usd_400k']:,.1f}",
                     f"{b['invalid']}/500" if "invalid" in b else f"incomplete ({b['pairs_done']} pairs)",
                     q("vs_truth", "clue_mislabel"), q("vs_truth", "key_recall"),
                     q("vs_stronger_referee", "clue_mislabel"), q("vs_stronger_referee", "key_recall"),
                     "–" if not a else f"{a['agree4']}/{a['n']} / {a['agree3']}/{a['n']}",
                     "–" if not a else f"{a['keys_lost']} / {a['keys_gained']}"])
    return "### Batch test (same 125 targets, effort medium; variant ending in 1 = unbatched run)\n\n" + table(head, rows)


# ------------------------------------------------------------------ tables
def pc(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def num(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def llm_row(name: str, m: dict) -> list:
    c, r = m["clue_mislabel"], m["key_recall"]
    w = c["w_slot"] or {}
    q = m["clue_recall"]
    return [name, f"{c['k']}/{c['n']} = {pc(c['rate'])}", f"{pc(c['ub95'])} / {pc(c['ub99'])}",
            f"{pc(w.get('rate'))} ({pc(w.get('ub95'))} / {pc(w.get('ub99'))})",
            f"{r['k']}/{r['n']} = {pc(r['rate'])}", pc((r["w_slot"] or {}).get("rate")), num(m["kappa4"]),
            num(m["kappa3"]), f"{q['k']}/{q['n']} = {pc(q['rate'])}", m["invalid"]]


LLM_HEAD = ["method", "clue-mislabel (unweighted)", "upper 95% / 99%", "weighted rate (UB 95 / 99)",
            "answer-key recall", "weighted recall", "kappa 4-class", "kappa 3-class", "true clues kept as CLUE", "invalid"]
FLAG_HEAD = ["screen", "share flagged", "weighted", "answer-key recall", "weighted", "precision",
             "answer keys left among unflagged (weighted)"]


def flag_row(name: str, f: dict) -> list:
    s, r, p, u = f["share_flagged"], f["recall"], f["precision"], f["left_in_unflagged"]
    return [name, f"{s['k']}/{s['n']} = {pc(s['rate'])}", pc((s["w_slot"] or {}).get("rate")),
            f"{r['k']}/{r['n']} = {pc(r['rate'])}", pc((r["w_slot"] or {}).get("rate")),
            f"{p['k']}/{p['n']} = {pc(p['rate'])}", f"{pc(u['rate'])} ({pc((u['w_slot'] or {}).get('rate'))})"]


def render(res: dict, use: dict, agree: dict, phase: str) -> str:
    out = [f"## {phase.upper()} results ({res['n_truth']} of {res['n_pairs']} pairs have truth: "
           f"{res['truth_by_label']})\n"]
    out.append("### LLM contestants\n\n" + table(LLM_HEAD, [llm_row(DISPLAY[m], v) for m, v in res["llm"].items()
                                                          if m in LLMS]))
    refs = [llm_row(DISPLAY[m] + " (referee: scored against truth it helped make)", v)
            for m, v in res["llm"].items() if m in REFEREES]
    if refs:
        out.append("### Referees (reference only)\n\n" + table(LLM_HEAD, refs))
    if res.get("repaired"):
        out.append("### Sensitivity (not the registered scoring): unparsable replies with missing closing brackets "
                   "added\n\n" + table(LLM_HEAD, [llm_row(DISPLAY[m] + " (repaired)", v)
                                                   for m, v in res["repaired"].items()]))
    for name, group in res.get("sensitivity", {}).items():
        out.append(f"### Sensitivity: all pairs, truth = {name}\n\n"
                   + table(LLM_HEAD, [llm_row(DISPLAY.get(m, m), v) for m, v in group.items()]))
    r = res["rules"]
    out.append("### Rules and screen as answer-key flags\n\n" + table(FLAG_HEAD, [
        flag_row("rules alone (same-event)", r["flag"]),
        flag_row("rules, cross-event ladder variant", r["flag_cross_event_variant"])]
        + [flag_row(f"screen {k}", v) for k, v in res["screen"].items()]))
    out.append(f"Coverage (share of all pairs with enough data): correlation {pc(res['coverage']['correlation'])}, "
               f"Engle-Granger {pc(res['coverage']['engle_granger'])}.\n")
    out.append("### Screen on covered pairs only\n\n" + table(FLAG_HEAD, [
        flag_row(f"screen {k}", v["covered_only"]) for k, v in res["screen"].items()]))
    out.append("### Combinations\n\n" + table(FLAG_HEAD, [flag_row(k, v) for k, v in res["combos"].items()
                                                          if "share_flagged" in v]))
    out.append(table(LLM_HEAD, [llm_row(k, v) for k, v in res["combos"].items() if "clue_mislabel" in v]))
    for title, key, cols in (("4-class", "confusion4", LABELS), ("3-class", "confusion3", CLASS3)):
        out.append(f"### Confusion matrices, {title} (rows = truth)\n")
        for m, v in list(res["llm"].items()) + [("rules", res["rules"])]:
            c = v[key]
            heads = list(next(iter(c.values())))
            out.append(f"**{DISPLAY.get(m, m)}**\n\n" + table(["truth \\ said"] + heads,
                                                             [[t] + [c[t][h] for h in heads] for t in cols]))
    out.append("### Referee agreement\n")
    out.append(f"{agree['agree4']}/{agree['n_both']} agree on the 4-class label (kappa {num(agree['kappa4'], 3)}), "
               f"{agree['agree3']}/{agree['n_both']} on the 3-class label (kappa {num(agree['kappa3'], 3)}).\n")
    t = agree["table_opus_rows_gpt_cols"]
    out.append(table(["Opus \\ GPT"] + list(t), [[x] + [t[x][y] for y in t] for x in t]))
    rows = []
    for name, u in use.items():
        p = u.get("projection_400k", {})
        money = lambda k: "–" if p.get(k) is None else f"${p[k]:,.0f}"  # noqa: E731
        rows.append([DISPLAY[name], u["targets"], f"{u['wall_s'] / 60:.0f} min", num(u.get("wall_median_s"), 1),
                     f"{u.get('tokens_in', 0):,} / {u.get('tokens_out', 0):,}" if "tokens_in" in u else "–",
                     "estimate" if "ESTIMATE" in u.get("tokens_basis", "") else "measured",
                     "–" if u.get("sample_cost_standard_api_usd") is None else
                     f"${u['sample_cost_standard_api_usd']:.2f}", money("batch_usd"),
                     "–" if p.get("sequential_hours") is None else f"{p['sequential_hours']:,.0f} h"])
    out.append("### Cost and time\n\n" + table(
        ["labeller", "targets done", "wall (sum)", "median s/call", "tokens in / out", "token basis",
         "this sample at standard API price (est.)", "400k pairs, Batch API (est.)", "400k pairs, one call at a time (est.)"],
        rows))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    sample = read_json(SAMPLE)
    labels, records = load_all(sample)
    phase = "final" if args.final else "provisional"
    truth = provisional_truth(sample, labels)
    extra, accept = {}, {}
    if args.final:
        adj, problems = read_adjudication(os.path.join(OUT, "adjudicate.csv"))
        if problems:
            sys.exit(f"{len(problems)} rows need a valid ARJUN_LABEL, e.g. {problems[:20]}")
        truth = final_truth(sample, labels, adj)
        accept = accepted(adj)
        overrule = {}
        for ref, col in (("opus", "opus_label"), ("sol", "gpt_label")):
            k = sum(r["ARJUN_LABEL"] != r[col] for r in adj)
            overrule[ref] = {"overruled": k, "of": len(adj)}
        spot = [r for r in adj if r["spot_check"] == "1"]
        k = sum(r["ARJUN_LABEL"] != r["opus_label"] for r in spot)
        k3 = sum(class3(r["ARJUN_LABEL"]) != class3(r["opus_label"]) for r in spot)
        from scipy.stats import beta

        ci = lambda k, n: [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,  # noqa: E731
                           float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]
        extra = {"overrule": overrule, "either_rows": sorted(accept),
                 "spot_check": {"n": len(spot), "changed4": k, "ci95_4": ci(k, len(spot)) if spot else None,
                                "changed3": k3, "ci95_3": ci(k3, len(spot)) if spot else None}}
    res = evaluate(sample, labels, truth, accept, "kappa2" if args.final else "kappa3")
    res.update(phase=phase, referee_mode=referee_mode(sample, labels), **extra)
    rows = truth_rows(sample, truth, accept)
    res["repaired"] = {}
    for m in res["llm"]:
        if res["llm"][m]["invalid_all_pairs"]:
            fixed = repaired_labels(sample, records[m])
            res["repaired"][m] = {**label_metrics(rows, lambda r: fixed[r["pair_id"]]["label"]),
                                  "invalid_all_pairs": sum(v["label"] == "INVALID" for v in fixed.values())}
    if res["referee_mode"] == "two-referee":
        res["sensitivity"] = sensitivity(sample, labels, list(res["llm"]))
    agree = referee_agreement(sample, labels)
    calib_path = os.path.join(OUT, "calibration.json")
    calib = read_json(calib_path) if os.path.exists(calib_path) else {}
    use = usage(records, calib)
    res["batch"] = (batch_results(sample, labels, truth, calib, accept=accept)
                    if res["referee_mode"] == "two-referee" else {})
    write_json(os.path.join(OUT, "batch_labels.json"),
               {v: batch_labels(sample, read_jsonl(os.path.join(RUN, f"batch_{v}.jsonl"))) for v in BATCH_VARIANTS})
    write_json(os.path.join(OUT, "labels.json"), labels)
    write_json(os.path.join(OUT, "usage.json"), use)
    write_json(os.path.join(OUT, f"metrics_{phase}.json"), {**res, "referees": agree})
    with open(os.path.join(OUT, f"tables_{phase}.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(render(res, use, agree, phase))
        if res["batch"]:
            f.write("\n" + render_batch(res["batch"]))
    print(f"{phase}: truth for {res['n_truth']} pairs; complete: {sorted(res['llm'])}; incomplete: {res['incomplete']}")


if __name__ == "__main__":
    main()
