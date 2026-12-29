"""Equal-tools smoke (D-90 item 5): cut a FRESH bank down to N hidden_price tasks disjoint from the pilot and from M5.

    python scripts/method/smoke_disjoint_bank.py <fresh bank dir> <out bank dir> --n 6 --m5 <M5 bank dir>

Disjoint = the task's ticker / market id / event / denied tickers meet none of: every pilot candidate's seal keys
(all pulls, candidate and live folders, explore AND confirm, dropped clusters included), the M5 bank's identities, the
base-rate refusal set. At most one task per event. Seeded order (SHA-256 of the task id). Writes tasks + targets +
a manifest with fresh SHA-256s; prints the chosen task ids (JSON). Reads no price; copies the lines as they are.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.method import seal  # noqa: E402
from implied.method.bank import pilot_drop  # noqa: E402
from implied.method.bank.tasks import check_bank  # noqa: E402
from implied.method.signals import pilot_refusal  # noqa: E402


def _norm(t) -> str:
    return pilot_drop._norm(t)


def pilot_keys(cand_dir: Path) -> set:
    keys = set()
    for f in sorted([*cand_dir.glob("pilot_pull_*.json"), *(cand_dir / "live").glob("pilot_pull_*.json")]):
        for c in json.loads(f.read_text(encoding="utf-8")).get("candidates") or ():
            keys |= seal._candidate_keys(c)
    return keys


def task_keys(t: dict) -> set:
    k = {f"tk:{_norm(x)}" for x in (t.get("ticker"), t.get("market_id"), *(t.get("denied_tickers") or ())) if x}
    if t.get("event_ticker"):
        k.add(f"ev:{t['event_ticker']}")
    return k | {f"task:{t['task_id']}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--mode", default="hidden_price")
    ap.add_argument("--m5", required=True)
    ap.add_argument("--candidates", default=str(ROOT / "eval" / "method_v1" / "pilot"))
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; a bank is never overwritten")
    rep = check_bank(src)
    if rep["problems"]:
        raise SystemExit(f"{src} fails check_bank: {rep['problems'][0]}")
    blocked = pilot_keys(Path(a.candidates)) | pilot_drop.overlap_keys(pilot_drop.m5_identities(a.m5))
    refuse = pilot_refusal.load_refusal(Path(a.candidates))
    lines = [x for x in (src / "tasks" / f"{a.mode}.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    tasks = sorted((json.loads(x) for x in lines), key=lambda t: hashlib.sha256(t["task_id"].encode()).hexdigest())
    chosen, events, skipped = [], set(), {"pilot_or_m5": 0, "refusal": 0, "same_event": 0}
    for t in tasks:
        if len(chosen) >= a.n:
            break
        k = task_keys(t)
        if k & blocked:
            skipped["pilot_or_m5"] += 1
            continue
        if any(refuse.hits(x) for x in (t.get("ticker"), t.get("event_ticker"), *(t.get("denied_tickers") or ())) if x):
            skipped["refusal"] += 1
            continue
        if t["event_ticker"] in events:
            skipped["same_event"] += 1
            continue
        events.add(t["event_ticker"])
        chosen.append(t)
    if len(chosen) < a.n:
        raise SystemExit(f"only {len(chosen)} disjoint {a.mode} tasks in {src} (wanted {a.n}); skipped {skipped}")
    ids = [t["task_id"] for t in chosen]
    want = set(ids)
    tl = [x for x in lines if json.loads(x)["task_id"] in want]
    tg = [x for x in (src / "targets" / "targets.jsonl").read_text(encoding="utf-8").split("\n")
          if x.strip() and json.loads(x)["task_id"] in want]
    if len(tg) != len(tl):
        raise SystemExit(f"{len(tl)} tasks but {len(tg)} targets")
    files = {}
    for rel, rows in ((f"tasks/{a.mode}.jsonl", tl), ("targets/targets.jsonl", tg)):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest().upper()  # check_bank compares upper-case hex
    src_manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8")) if (src / "manifest.json").exists() else {}
    (out / "manifest.json").write_text(json.dumps({"files": files, "derived_from": str(src), "purpose": "equal-tools SMOKE "
                                                   "(D-90 item 5); disjoint from pilot candidates, M5 and the refusal set",
                                                   "bank_id": src_manifest.get("bank_id"), "as_of": src_manifest.get("as_of"),
                                                   "task_ids": ids, "skipped": skipped}, indent=1, sort_keys=True),
                                       encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(out), "task_ids": ids, "skipped": skipped}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
