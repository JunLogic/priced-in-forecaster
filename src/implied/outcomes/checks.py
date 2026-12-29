"""The checks R1 to R7 on a finished build (DATASET_SPEC section 7).

    python -m implied.outcomes.checks --data E:/priced-in-pc/model_data/outcome-v1 --world world.pkl [--again OTHER_BUILD] [--rebuild 200]

``world.pkl`` is what ``build --keep-world`` leaves. Nothing here opens the answers of the test questions. Exit code 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..forecaster.exclusions import check_rows
from ..method.bank import twins as T
from . import rules as R
from .facts import Builder, check_known
from .links import row_for
from .load import load_labels, load_rows
from .related import Related
from .source import Banned


def r1_rebuild(w, picks, cluster, vectorizer, rows: dict, n: int, count_tokens, log=print) -> dict:
    """``n`` rows, picked by hash, built again from a world in which everything after as_of is deleted."""
    by_id = {f"{R.VERSION}:{w.ids[p.market]}:{p.as_of.isoformat()}": p for ps in picks.values() for p in ps}
    some = sorted(rows, key=lambda x: R.h("R1", x))[:n]
    days = defaultdict(list)
    for x in some:
        days[by_id[x].as_of].append(x)
    full, bad, t0 = Related(w, vectorizer=vectorizer), [], time.time()
    for k, (day, ids) in enumerate(sorted(days.items()), 1):
        cut = w.truncated(R.ts(day))
        rel = Related.__new__(Related)
        rel.__dict__.update(full.__dict__)
        rel.cut_to(cut)
        b = Builder(cut, rel, cluster, count_tokens=count_tokens)
        for x in ids:
            again = b.row(by_id[x])
            was = {a: v for a, v in rows[x].items() if a not in ("weight", "primary")}
            if json.dumps(again, ensure_ascii=False) != json.dumps(was, ensure_ascii=False):
                bad.append({"row_id": x, "differs": [a for a in was if json.dumps(again.get(a)) != json.dumps(was[a])]})
        if k % 20 == 0:
            log(f"R1: {k}/{len(days)} dates, {time.time() - t0:.0f} s, {len(bad)} different")
    return {"rows": len(some), "dates": len(days), "different": bad, "pass": not bad}


def r2_excluded(w, rows: list) -> dict:
    """No excluded event, market or twin as a question, a related market or a source. The twin rule here is the module's own, unchanged:
    each market's own wording, and the module's own reading of the deadline."""
    check_rows(rows, "outcome-v1")
    banned = Banned.load()
    used = {("event", r["event_id"]) for r in rows} | {("event", x["event_id"]) for r in rows for x in r["facts"]["related"]}
    used |= {("event", x["event"]) for r in rows for x in r["facts"]["plain_words"]["results"]}
    markets = {r["market_id"] for r in rows} | {x["market_id"] for r in rows for x in r["facts"]["related"]}
    bad = [e for _, e in used if banned.why(e)] + [m for m in markets if banned.why("", m)]
    status = {e.id: e.banned for e in w.events}
    bad += [e for _, e in used if status.get(e)]
    # Sources of a count: every event with a settlement in memory. The builder never loads one for an excluded event.
    leaked = [e.id for e in w.events if (e.banned or e.dropped) and any(w.settled[i] < R.NEVER for i in e.markets)]
    # The twin rule once more, this time with the module itself on the real rows of both sides.
    mine = sorted(w.at[m] for m in markets)
    kept_out, seen = [], set()
    for k, e in enumerate(w.events):
        if e.banned and not e.banned.startswith("twin"):
            for i in e.markets:
                key = (k, int(w.unit[i]), int(w.deadline[i]))
                if key not in seen:
                    seen.add(key)
                    kept_out.append(i)
    index = T.TwinIndex([row_for(w, i) for i in mine + kept_out])
    out = {w.events[w.ev[i]].id for i in kept_out}
    twins = {}
    for i in mine:
        hit = [t for t in index.twins(w.ids[i]) if w.events[w.ev[w.at[t]]].id in out]
        if hit:
            twins[w.ids[i]] = hit[:2]
    asked = {r["market_id"] for r in rows}
    return {"events and markets checked": len(used) + len(markets), "excluded": sorted(set(bad)), "settlements in memory of excluded events": leaked,
            "excluded markets compared": len(kept_out), "twins found again (questions)": {k: v for k, v in twins.items() if k in asked},
            "twins found again (related markets)": {k: v for k, v in twins.items() if k not in asked}, "pass": not bad and not leaked and not twins}


def r3_splits(rows: list, labels: dict) -> dict:
    """No event or cluster in two splits; answers of one split public before the next one starts; nothing in December."""
    ev, cl = defaultdict(set), defaultdict(set)
    for r in rows:
        ev[(r["venue"], r["event_id"])].add(r["split"])
        cl[r["cluster_id"]].add(r["split"])
    first = {s: R.ts(R.SPLIT[s].first) for s in R.SPLIT}
    late = [x for x, y in labels["train"].items() if y["settled_ts"] >= first["tune"]] + [x for x, y in labels["tune"].items() if y["settled_ts"] >= first["test"]]
    known = [t for r in rows for t in [R.ts(r["as_of"])] + [x["known_at"] for x in r["facts"]["related"] + r["facts"]["news"]]]
    out = {"events in two splits": [k for k, v in ev.items() if len(v) > 1], "clusters in two splits": [k for k, v in cl.items() if len(v) > 1],
           "settled after the next split starts": late, "last fact": R.day_of(max(known)).isoformat(),
           "outside the dates": [r["row_id"] for r in rows if not R.SPLIT[r["split"]].first <= date.fromisoformat(r["as_of"]) < date.fromisoformat(r["deadline"]) <= R.SPLIT[r["split"]].last]}
    out["pass"] = not (out["events in two splits"] or out["clusters in two splits"] or late or out["outside the dates"]) and max(known) < R.CUTOFF
    return out


_OURS = re.compile(r"(?:settled before this date|would have resolved (?:YES|NO)|it resolved (?:YES|NO)|times before: \d+ resolved YES|The latest one resolved (?:YES|NO)|was settled before this date)")


def r4_words(w, rows: list) -> dict:
    """To be read by hand: "resolved" or "settled" outside our own fixed sentences, and the question's own settled value in the text. Training and tuning only."""
    words, values = [], []
    for r in rows:
        if r["split"] == "test":
            continue
        text = _OURS.sub(" ", r["prompt"])
        for m in re.finditer(r"\b(?:resolved|settled)\b", text, re.I):
            words.append({"row_id": r["row_id"], "text": text[max(0, m.start() - 70):m.end() + 50].replace("\n", " / ")})
        v = str(w.value[w.at[r["market_id"]]] or "").strip()
        if len(v) >= 2 and v.lower() not in ("yes", "no") and re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", r["prompt"], re.I):
            at = re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", r["prompt"], re.I).start()
            values.append({"row_id": r["row_id"], "value": v, "text": r["prompt"][max(0, at - 70):at + 50].replace("\n", " / ")})
    return {"words": words, "own settled value in the text": values}


def r5_own_price(rows: list) -> dict:
    """Neither the question's own price nor one of its event or cluster in the prompt."""
    of = {r["event_id"]: r["cluster_id"] for r in rows}
    bad = [r["row_id"] for r in rows for x in r["facts"]["related"]
           if x["market_id"] == r["market_id"] or x["event_id"] == r["event_id"] or of.get(x["event_id"]) == r["cluster_id"]]
    bad += [r["row_id"] for r in rows if re.search(r"%: " + re.escape(r["question"]) + r"$", r["prompt"], re.M)]
    return {"rows": len(rows), "bad": sorted(set(bad)), "pass": not bad}


def r6_position(rows: list, labels: dict) -> dict:
    """Can the row's place, name, length and horizon alone guess the answer on tuning? 5 folds, clusters kept whole."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = np.array([[i, R.h("R6", r["row_id"]) / 16 ** 12, r["n_chars"], r["horizon_days"]] for i, r in enumerate(rows)], dtype=float)
    y = np.array([labels[r["row_id"]]["outcome"] for r in rows])
    g = np.array([r["cluster_id"] for r in rows])

    def auc(cols, model=None):
        p = np.zeros(len(y))
        for a, b in GroupKFold(5).split(x, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[a][:, cols], y[a])
            p[b] = m.predict_proba(x[b][:, cols])[:, 1]
        return round(float(roc_auc_score(y, p)), 4)
    fit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
    names = ("position", "row_id hash", "n_chars", "horizon_days")
    out = {"rows": len(y), "AUC, cross-validated": auc([0, 1, 2, 3]), "AUC, fitted and scored on the same rows": round(float(roc_auc_score(y, fit.predict_proba(x)[:, 1])), 4),
           "AUC of each alone": {n: auc([i]) for i, n in enumerate(names)}}
    out["pass"] = 0.40 <= out["AUC, cross-validated"] <= 0.60
    return out


def r7_same(data: Path, again: Path) -> dict:
    a, b = (json.loads((p / "manifest.json").read_text(encoding="utf-8"))["files_sha256"] for p in (data, again))
    bad = [k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
    return {"files": len(a), "different": bad, "pass": not bad}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--world")
    ap.add_argument("--again")
    ap.add_argument("--headlines", action="store_true", help="check the version with headlines (R1 is then left out)")
    ap.add_argument("--rebuild", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    t0, data = time.time(), Path(a.data)
    log = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    rows = [r for s in R.SPLIT for r in load_rows(s, news=a.headlines, data=data)]
    labels = {s: load_labels(s, data=data) for s in ("train", "tune")}
    out: dict = {}
    for r in rows:
        check_known(r, R.ts(r["as_of"]))
    out["known_at"] = {"rows": len(rows), "pass": True}
    out["R3"], out["R5"] = r3_splits(rows, labels), r5_own_price(rows)
    out["R6"] = r6_position([r for r in rows if r["split"] == "tune"], labels["tune"])
    if a.again:
        out["R7"] = r7_same(data, Path(a.again))
    if a.world:
        with open(a.world, "rb") as f:
            w, picks, cluster, vectorizer = pickle.load(f)
        out["R4"] = r4_words(w, rows)
        log("R3 to R7 done")
        out["R2"] = r2_excluded(w, rows)
        log(f"R2 {'pass' if out['R2']['pass'] else 'FAIL'}")
        if a.rebuild and not a.headlines:
            from .build import token_counter
            out["R1"] = r1_rebuild(w, picks, cluster, vectorizer, {r["row_id"]: r for r in rows}, a.rebuild, token_counter(), log)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    short = {k: {x: (len(y) if isinstance(y, (list, dict)) and x != "AUC of each alone" else y) for x, y in v.items()} for k, v in out.items()}
    log(json.dumps(short, indent=1))
    failed = [k for k, v in out.items() if v.get("pass") is False]
    log("FAILED: " + ", ".join(failed) if failed else "all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
