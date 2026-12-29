"""Coverage on the full index, three readings side by side (``python -m implied.news coverage-full``):

* ``v1_as_committed`` (PRIMARY, the Prompt 56 gate): relevance-v1 with the committed search, including its 400,000-row
  candidate cap;
* ``v1_uncapped``: the same rule without the cap (shows what the cap does);
* ``v2`` (SECONDARY, never the gate): relevance-v2, ranking without the cap.
Every reading uses the same 300 questions, key terms, top 10 and strict as-of cut. No outcome or price is read.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from . import config as C
from .coverage import GATE, MIN_SHARED, RULE_VERSION, TOP_K, plan_share, wilson
from .fastsearch import FastIndex
from .index import connect
from .relevance_v2 import RULE_VERSION_V2, relevant_v2
from .search import MAX_CANDIDATES, parse_as_of
from .textnorm import key_terms

READINGS = ("v1_as_committed", "v1_uncapped", "v2")
THIN = (("0.25", (20, 5)), ("0.5", (20, 10)), ("0.75", (20, 15)))
HANDCHECK_N, HANDCHECK_SEED = 40, 0


def evaluate(fi: FastIndex, q: dict, reading: str, k: int = TOP_K, doc_mod: Optional[tuple] = None) -> dict:
    terms = key_terms(q["question"])
    hits, info = fi.search(terms, parse_as_of(q["as_of"]), k, doc_mod=doc_mod,
                           cap=MAX_CANDIDATES if reading == "v1_as_committed" else None)
    if reading == "v2":
        rel = [relevant_v2(terms, tt, h.matched_core, info["df"]) for h, tt in zip(hits, info["title_terms"])]
    else:
        rel = [len(h.matched_core) >= MIN_SHARED and len(terms) >= MIN_SHARED for h in hits]
    shared = [len(h.matched_core) for h in hits]
    return {"qid": q["qid"], "as_of": q["as_of"], "venue": q["venue"], "category": q["category"], "key_terms": terms,
            "n_candidates": info["n_candidates"], "covered": any(rel), "n_relevant": sum(rel),
            "covered_ge3": any(s >= 3 for s in shared) and len(terms) >= 3,
            "covered_half": any(s >= max(2, math.ceil(len(terms) / 2)) for s in shared) and len(terms) >= 2,
            "relevant_docs": [{"url": h.url, "domain": h.domain, "first_seen": h.first_seen, "shared": h.matched_core}
                              for h, r in zip(hits, rel) if r],
            "_titles": [(h.title, h.domain, h.first_seen, h.matched_core) for h, r in zip(hits, rel) if r]}


def share(rows: list, key: str = "covered") -> dict:
    n, c = len(rows), sum(1 for r in rows if r[key])
    lo, hi = wilson(c, n)
    return {"k": c, "n": n, "share": round(c / n, 4) if n else 0.0, "ci95_wilson": [round(lo, 4), round(hi, 4)]}


def summarize(rows: list, reading: str) -> dict:
    out = {"rule": RULE_VERSION_V2 if reading == "v2" else RULE_VERSION, "covered": share(rows)}
    if reading != "v2":
        out["covered_ge3"], out["covered_half"] = share(rows, "covered_ge3"), share(rows, "covered_half")
    for f in ("venue", "category"):
        n, c = Counter(r[f] for r in rows), Counter(r[f] for r in rows if r["covered"])
        out[f"by_{f}"] = {k: {"n": v, "covered": c[k]} for k, v in n.most_common(15)}
    return out


def handcheck(rows: list, qtext: dict, n: int = HANDCHECK_N, seed: int = HANDCHECK_SEED) -> str:
    """Reading aid with third-party headlines: local only, never committed."""
    cov = [r for r in rows if r["covered"]]
    out = []
    for r in random.Random(seed).sample(cov, min(n, len(cov))):
        out.append(f"{r['qid']} [{r['as_of']}] {qtext[r['qid']]}\n  terms: {r['key_terms']}")
        out += [f"    - ({','.join(c)}) {t[:140]}  <{d}, {fs}>" for t, d, fs, c in r["_titles"][:3]]
    return "\n".join(out) + "\n"


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.news coverage-full", description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--index", default=None)
    ap.add_argument("--questions", default=str(C.EVAL_DIR / "questions.json"))
    ap.add_argument("--out", default=str(C.EVAL_DIR / "coverage_FULL.json"))
    ap.add_argument("--handcheck-dir", default=None, help="write the local reading files here (default <root>)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    qs = json.loads(Path(a.questions).read_text(encoding="utf-8"))["questions"]
    qtext = {q["qid"]: q["question"] for q in qs}
    con = connect(Path(a.index) if a.index else root / "index.sqlite", readonly=True)
    t0 = time.time()
    fi = FastIndex(con)
    plan = plan_share(root)
    res: dict = {"label": "FULL" if plan["files_ok"] == plan["plan_files"] else "PARTIAL", "gate": GATE, "top_k": TOP_K,
                 "plan": plan, "index_docs": int(len(fi.ids)), "readings": {}, "per_question": {}}
    res["index_files"] = con.execute("SELECT count(*) FROM files").fetchone()[0]
    if res["index_files"] != plan["files_ok"]:
        res["label"] = "PARTIAL"
    for reading in READINGS:
        rows = [evaluate(fi, q, reading) for q in qs]
        s = summarize(rows, reading)
        s["covered_share_when_indexed_docs_thinned_to"] = {
            f: share([evaluate(fi, q, reading, doc_mod=m) for q in qs])["share"] for f, m in THIN} | {"1.0": s["covered"]["share"]}
        res["readings"][reading] = s
        Path(a.handcheck_dir or root, f"handcheck_FULL_{reading}.txt").write_text(handcheck(rows, qtext), encoding="utf-8")
        res["per_question"][reading] = [{k: v for k, v in r.items() if k != "_titles"} for r in rows]
        print(f"{reading}: {s['covered']} ({time.time() - t0:.0f}s)", flush=True)
    cap = [r["n_candidates"] for r in res["per_question"]["v1_uncapped"]]
    res["questions_over_the_candidate_cap"] = sum(1 for c in cap if c > MAX_CANDIDATES)
    res["gate_passed_primary"] = res["readings"]["v1_as_committed"]["covered"]["share"] >= GATE
    con.close()
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=1))
    return 0
