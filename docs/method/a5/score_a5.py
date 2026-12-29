"""A5 scores, once. 1) the frozen command's own score; 2) the set added in the plan on 23 Dec: only `odds_pattern` flags leave a question out. Frozen code untouched."""
import json, sys, collections
from pathlib import Path
from implied.method.harness import bench as B
bank = "a5-20261223b"; out = Path(sys.argv[1])
real = B.leak_flags; allf = collections.defaultdict(collections.Counter); cur = {}
main = B.score([bank], arms=("S+M", "V4+M"))
def rec(tr, *a):
    x, y = real(tr, *a); p = Path(tr).parts; i = p.index(bank); allf[(p[i+1], p[i+2])].update(str(f.get("class") or f.get("kind") or f.get("reason")) for f in x); return x, y
B.leak_flags = rec; B.bank_rows(bank, ("S+M", "V4+M"))
def odds(tr, *a):
    x, y = real(tr, *a); return [f for f in x if f["kind"] == "odds_pattern"], y
B.leak_flags = odds; second = B.score([bank], arms=("S+M", "V4+M")); B.leak_flags = real
both = {t for t in main["rows"]["S+M"] if t in main["rows"]["V4+M"]}
flags = {arm: {c: sorted(t for (a, t), k in allf.items() if a == arm and c in k and t in both) for c in sorted({c for k in allf.values() for c in k})} for arm in ("SpM", "V4pM")}
res = {"bank": bank, "pairs_complete": len(both), "valid": {a: sum(main["rows"][a][t]["valid"] for t in both) for a in ("S+M", "V4+M")},
       "flags": flags, "main": main["paired"], "only_odds_pattern": second["paired"], "raw": main}
out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("pairs_complete", "valid", "main", "only_odds_pattern")}, indent=1)); print({a: {c: len(v) for c, v in f.items()} for a, f in flags.items()})
