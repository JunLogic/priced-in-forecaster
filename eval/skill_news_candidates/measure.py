"""Before/after of the skill news search on 20 skill queries (bench-2 market titles), read-only on the skill news index.
usage: python -I measure.py <src dir> <out.json>"""
import gzip, json, sqlite3, sys, time
src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
from implied.news import search as S
from implied.news.index import connect
from implied.news.textnorm import key_terms
IDX = "E:/priced-in-pc/skill_data/news/index-20261129-s2.sqlite"
AS_OF = S.parse_as_of("2026-12-21T08:00:00Z")      # the index's covered_until: fixed, so later refreshes add nothing
tasks = json.load(open("C:/Users/user/.claude/jobs/3e4a26b5/tmp/bench2_tasks.json", encoding="utf-8"))["tasks"]
rows = json.load(gzip.open("E:/priced-in-pc/skill_data/snapshots/20261221T100600Z/rows.json.gz", "rt", encoding="utf-8"))
title = {r["ticker"]: r["title"] for r in rows}
con = connect(IDX, readonly=True)
t_as = int(AS_OF.timestamp())
res = []
BROAD = ["Will Trump sign the bill?", "Will the state government announce new rules?", "Will China and the US agree?",
         "Will the state court rule on the police case in 2026?", "Will the world see a court ruling on Trump in 2026?",
         "Will US police report a rise in 2026?", "Will the state of the world economy improve in 2026?"]
for t in tasks + [{"ticker": f"broad:{i}", "q": q} for i, q in enumerate(BROAD)]:
    q = t.get("q") or title[t["ticker"]]
    terms = list(dict.fromkeys(key_terms(q)))
    match = " OR ".join('"' + x.replace('"', "") + '"' for x in terms)
    n_cand = con.execute("SELECT count(*) FROM docs d WHERE d.id IN (SELECT rowid FROM fts WHERE fts MATCH ?) AND d.first_seen < ?",
                         (match, t_as)).fetchone()[0] if terms else 0
    t0 = time.perf_counter()
    hits = S.search_question(con, q, AS_OF, 8)
    dt = time.perf_counter() - t0
    res.append({"ticker": t["ticker"], "query": q, "terms": terms, "n_candidates": n_cand, "over_cap": n_cand > S.MAX_CANDIDATES,
                "seconds": round(dt, 3), "hits": [[h.doc_id, round(h.score, 6), h.first_seen] for h in hits]})
    print(f"{t['ticker'][:28]:28} cand {n_cand:>8} {'OVER' if n_cand > S.MAX_CANDIDATES else '    '} {dt:6.2f}s", flush=True)
json.dump({"src": src, "index": IDX, "as_of": AS_OF.isoformat(), "max_candidates": S.MAX_CANDIDATES, "queries": res},
          open(out, "w", encoding="utf-8"), indent=1)
