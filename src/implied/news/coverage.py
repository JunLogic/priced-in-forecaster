"""Coverage of the question sample by the corpus, under a relevance rule fixed BEFORE any coverage was measured.

RULE (``RULE_VERSION`` = "relevance-v1", frozen with the commit that introduces this file):
  1. key terms of the question = ``textnorm.key_terms(question)`` (fixed stoplist, question words, years dropped);
  2. retrieve the BM25 top-10 (``search.search_question``) among documents first seen strictly before 00:00 UTC of
     the as-of date;
  3. a retrieved document is RELEVANT iff it shares >= 2 DISTINCT key terms with its title or entity tokens
     (URL-slug-only matches do not count);
  4. a question is COVERED iff at least one of its top-10 documents is relevant. A question with fewer than 2 key
     terms cannot be covered but stays in the denominator.
Gate (Prompt 56, NEWS_CONTEXT_PROPOSAL section 8): propose a news candidate only if covered share >= 0.40.
Sensitivity (reported, never the gate): >= 3 shared terms; >= half of the key terms shared (and >= 2).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Optional

from . import config as C
from . import manifest as M
from .index import connect
from .plan import build_plan
from .search import parse_as_of, search_question
from .textnorm import key_terms

RULE_VERSION = "relevance-v1"
TOP_K = 10
MIN_SHARED = 2
GATE = 0.40


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def evaluate_question(con, q: dict, k: int = TOP_K, doc_mod: Optional[tuple] = None) -> dict:
    terms = key_terms(q["question"])
    as_of = parse_as_of(q["as_of"])
    hits = search_question(con, q["question"], as_of, k, doc_mod) if len(terms) >= 1 else []
    shared = [len(h.matched_core) for h in hits]
    return {"qid": q["qid"], "as_of": q["as_of"], "venue": q["venue"], "category": q["category"],
            "n_key_terms": len(terms), "key_terms": terms, "n_hits": len(hits),
            "covered": any(s >= MIN_SHARED for s in shared) and len(terms) >= MIN_SHARED,
            "covered_ge3": any(s >= 3 for s in shared) and len(terms) >= 3,
            "covered_half": any(s >= max(2, math.ceil(len(terms) / 2)) for s in shared) and len(terms) >= 2,
            "best_shared": max(shared, default=0),
            "relevant_docs": [{"url": h.url, "domain": h.domain, "first_seen": h.first_seen, "shared": h.matched_core}
                              for h in hits if len(h.matched_core) >= MIN_SHARED and len(terms) >= MIN_SHARED]}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    out = {"rule": RULE_VERSION, "n": n, "gate": GATE}
    for key in ("covered", "covered_ge3", "covered_half"):
        k = sum(1 for r in rows if r[key])
        lo, hi = wilson(k, n)
        out[key] = {"k": k, "share": round(k / n, 4) if n else 0.0, "ci95_wilson": [round(lo, 4), round(hi, 4)]}
    out["n_questions_with_lt2_key_terms"] = sum(1 for r in rows if r["n_key_terms"] < MIN_SHARED)
    out["gate_passed"] = bool(n) and out["covered"]["share"] >= GATE
    for field in ("venue", "category"):
        cnt, cov = Counter(r[field] for r in rows), Counter(r[field] for r in rows if r["covered"])
        out[f"by_{field}"] = {k: {"n": v, "covered": cov[k]} for k, v in cnt.most_common(15)}
    return out


def plan_share(root: Path) -> dict:
    recs = M.load(Path(root) / "manifest.jsonl")
    plan = build_plan()
    ok = sum(1 for p in plan if recs.get(p.name, {}).get("status") == "ok")
    miss = sum(1 for p in plan if recs.get(p.name, {}).get("status") == "missing")
    return {"plan_files": len(plan), "files_ok": ok, "files_missing_404": miss, "share_of_plan_downloaded": round(ok / len(plan), 4),
            "bytes_ok": M.total_bytes(recs.values())}


def run(root: Path, questions_path: Path, index_path: Path, label: str, k: int = TOP_K) -> tuple[dict, list[dict]]:
    qs = json.loads(Path(questions_path).read_text(encoding="utf-8"))["questions"]
    con = connect(index_path, readonly=True)
    rows = [evaluate_question(con, q, k) for q in qs]
    n_docs = con.execute("SELECT count(*) FROM docs").fetchone()[0]
    n_files = con.execute("SELECT count(*) FROM files").fetchone()[0]
    curve = {}
    for frac, mod in (("0.25", (20, 5)), ("0.5", (20, 10)), ("0.75", (20, 15))):  # thinning of what is indexed
        rr = [evaluate_question(con, q, k, mod) for q in qs]
        curve[frac] = round(sum(1 for r in rr if r["covered"]) / len(rr), 4)
    con.close()
    summ = summarize(rows)
    summ["covered_share_when_indexed_docs_thinned_to"] = {**curve, "1.0": summ["covered"]["share"]}
    summ.update(label=label, plan=plan_share(root), index_files=n_files, index_docs=n_docs, top_k=k)
    return summ, rows


def handcheck_text(con, questions: list[dict], n: int, seed: int = 0, k: int = 3) -> str:
    """Local reading aid (never committed: it contains third-party headlines): n questions drawn at random among those
    the rule marks COVERED, with their top-k relevant headlines, for a human/agent precision check."""
    rng = random.Random(seed)
    cov = [q for q in questions if evaluate_question(con, q)["covered"]]
    out = []
    for q in rng.sample(cov, min(n, len(cov))):
        hits = [h for h in search_question(con, q["question"], parse_as_of(q["as_of"]), TOP_K) if len(h.matched_core) >= MIN_SHARED]
        out.append(f"{q['qid']} [{q['as_of']}] {q['question']}\n  terms: {key_terms(q['question'])}")
        out += [f"    - ({','.join(h.matched_core)}) {h.title[:120]}  <{h.domain}, {h.first_seen}>" for h in hits[:k]]
    return "\n".join(out)


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.news coverage")
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--questions", default=str(C.EVAL_DIR / "questions.json"))
    ap.add_argument("--index", default=None)
    ap.add_argument("--label", default="PARTIAL", help="PARTIAL (plan not fully downloaded) or FULL")
    ap.add_argument("--out", default=None, help="summary json (default eval/news_corpus/coverage_<label>.json)")
    ap.add_argument("--handcheck", type=int, default=0, help="also write N covered questions with headlines to --handcheck-out")
    ap.add_argument("--handcheck-out", default=str(C.ROOT / "handcheck.txt"))
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.handcheck:
        qs = json.loads(Path(a.questions).read_text(encoding="utf-8"))["questions"]
        con = connect(Path(a.index) if a.index else root / "index.sqlite", readonly=True)
        Path(a.handcheck_out).write_text(handcheck_text(con, qs, a.handcheck), encoding="utf-8")
        con.close()
    summ, rows = run(root, Path(a.questions), Path(a.index) if a.index else root / "index.sqlite", a.label)
    out = Path(a.out) if a.out else C.EVAL_DIR / f"coverage_{a.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summ, "per_question": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0
