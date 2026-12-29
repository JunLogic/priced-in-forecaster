"""Old (method-fix2, method-v0.3) against new (method-fix3, method-v0.4) L1 on stored smoke records. No model call.

Usage: python scripts/method/l1_recheck_fix3.py --reports <dir with <batch>.old.json and <batch>.new.json> \
           --batches <batch dir> ... --out <prefix>
The reports are the ``python -m implied.method check <records> --tasks <bank> --runs <batch> --out`` outputs of each
source tree. D-88.2's ``base_rate_tool`` is reported apart ("would fail under D-88.2"): stored records were made before the
runner filled the block, so every one of them fails it; it is NOT in the comparable pass number.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

NOT_COMPARABLE = {"base_rate_tool"}  # D-88.2: needs a runner-filled block that old records cannot have


def status_rates(batch: Path) -> dict:
    st = [json.loads(p.read_text(encoding="utf-8")) for p in batch.glob("*/status.json")]
    st = [s for s in st if s.get("state") == "done"]
    n = len(st) or 1
    return {"n_status": len(st), "no_tool_call_rate": round(sum(not s.get("tool_counts") for s in st) / n, 2),
            "unretrieved_source_rate": round(sum(bool(s.get("unretrieved_sources")) for s in st) / n, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--batches", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for b in map(Path, a.batches):
        old = json.loads((Path(a.reports) / f"{b.name}.old.json").read_text(encoding="utf-8"))
        new = json.loads((Path(a.reports) / f"{b.name}.new.json").read_text(encoding="utf-8"))
        comp = [r for r in new["records"] if all(v["ok"] for k, v in r["checks"].items() if k not in NOT_COMPARABLE)]
        fails = Counter(k for r in new["records"] for k, v in r["checks"].items() if not v["ok"] and k not in NOT_COMPARABLE)
        d882 = sum(1 for r in new["records"] if "base_rate_tool" in r["checks"] and not r["checks"]["base_rate_tool"]["ok"])
        rows.append({"batch": b.name, "n": new["summary"]["n_records"], "old_pass": old["summary"]["n_pass"],
                     "new_pass_comparable": len(comp), "new_failed_checks": dict(sorted(fails.items())),
                     "would_fail_d88_2": d882, "new_pass_incl_d88_2": new["summary"]["n_pass"],
                     "snippet_only": new["summary"].get("snippet_only"), **status_rates(b),
                     "old_checker": old["summary"]["checker_method_version"],
                     "new_checker": new["summary"]["checker_method_version"]})
    Path(a.out + ".json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    md = ["| batch | records | L1 pass old (fix2, v0.3) | L1 pass new (fix3, v0.4, comparable) | failed checks, new | would fail "
          "under D-88.2 (base_rate_tool) | snippet_only rate (records / items) | no_tool_call_rate | unretrieved_source_rate |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sn = r["snippet_only"] or {}
        f = lambda x: "-" if x is None else f"{x:.2f}"
        md.append(f"| {r['batch']} | {r['n']} | {r['old_pass']}/{r['n']} | **{r['new_pass_comparable']}/{r['n']}** | "
                  f"{', '.join(f'{k} {v}' for k, v in r['new_failed_checks'].items()) or '-'} | {r['would_fail_d88_2']}/{r['n']} | "
                  f"{f(sn.get('rate'))} / {f(sn.get('item_rate'))} | {r['no_tool_call_rate']:.2f} | {r['unretrieved_source_rate']:.2f} |")
    Path(a.out + ".table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
