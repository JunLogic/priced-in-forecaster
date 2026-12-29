"""The training ladder, one command per step (docs/model/TRAINING_PLAN.md, section 9; docs/model/RUN_SCHEDULE.md).

    run.py snapshot --from E:\\priced-in-pc\\model_data\\outcome-v1     copy a finished build (without the locked answers)
    run.py job --data <snapshot> --config T1                          one configuration; this is what the queue runs
    run.py status --data <snapshot>                                   the results so far (tuning data, not a test)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.outcome_model import data as D, ladder as G, looks as L  # noqa: E402

SNAPSHOTS = Path(r"E:\priced-in-pc\model_data\snapshots")


def snapshot(a) -> int:
    """A fixed copy of a build, so that a later build in the same folder cannot change a run that is under way. ``--from`` is the
    build itself or its ``with_headlines`` folder (rows from there, answers from the build). The locked folder is neither opened
    nor copied; only its hashes are kept."""
    src = Path(a.source)
    base = src.parent if src.name == "with_headlines" else src
    m, m0 = (json.loads((x / "manifest.json").read_text(encoding="utf-8")) for x in (src, base))
    if src != base and m["built_from"] != m0["files_sha256"]:
        raise SystemExit("the headlines were added to another build than the one in the folder above")
    files = {**m0["files_sha256"], **m["files_sha256"]}
    text = json.dumps({"version": m["version"], "headlines": bool(m["headlines"]), "files_sha256": files, "source": str(src),
                       "code_commit": m["code_commit"]}, indent=1, sort_keys=True) + "\n"
    out = Path(a.to)
    tmp = out / f"copying-{int(time.time())}"
    tmp.mkdir(parents=True)
    (tmp / "manifest.json").write_text(text, encoding="utf-8", newline="\n")
    for n in files:
        if "/" not in n:
            shutil.copy2((src if n in m["files_sha256"] else base) / n, tmp / n)
    rows = {s: D.load_rows(tmp, s) for s in ("train", "tune")}  # all guards and hashes, before anything can use the copy
    for s, rs in rows.items():
        D.load_labels(tmp, s, rs)
    final = out / D.version_of(tmp)
    if final.exists():
        print(final, "exists already; the new copy stays in", tmp)
        return 0
    tmp.rename(final)
    print(final, "headlines:", m["headlines"], {s: {"events": len({r["event_id"] for r in rs}), "clusters": len({r["cluster_id"] for r in rs}),
                                                 "rows": len(rs)} for s, rs in rows.items()})
    return 0


def job(a) -> int:
    from implied.outcome_model import jobs

    ctx = jobs.Context(a.data, a.runs, a.ledger, a.device, a.main or None)
    jobs.run(ctx, a.config, max_questions=a.max_questions)
    return 0


def status(a) -> int:
    v = D.version_of(a.data) if a.data else None
    lines = L.read(a.ledger)
    print(f"TUNING RESULTS, not a test. {len(lines)} of {L.LIMIT} looks used. Brier: lower is better.")
    print(f"{'look':>4} {'data':8} {'run':6} {'Brier':>7} {'log':>7} {'AUC':>6} {'cal.err':>7} {'Brier, cross-fitted':>20}  note")
    for x in lines:
        if v is None or x["dataset"] == v:
            s = x["official"]
            print(f"{x['look']:>4} {x['dataset']:8} {x['config']:6} {s['brier']:7.4f} {s['log']:7.4f} {s['auc']:6.3f} {s['ece']:7.3f} "
                  f"{x['official_crossfit']['brier']:20.4f}  {x['note']}")
    if v:
        u = {x["config"]: x["official"]["brier"] for x in lines if x["dataset"] == v}
        if "U1" in u and "U2" in u and u["U1"] < u["U2"]:
            print("WARNING: U1 beats U2, so the block in plain words has a fault: tell the lead (plan, rung 2)")
        for p in sorted((Path(a.runs) / v).glob("*/done.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d["status"] != "ok":
                print(f"{d['config']}: {d['status']}: {d.get('why')}")
            for o, c in (d.get("against") or {}).items():
                print(f"{d['config']} minus {o}: {c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] (tuning, descriptive)")
            if d.get("leak_check"):
                print("control run TX:", json.dumps(d["leak_check"]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot")
    p.add_argument("--from", dest="source", required=True)
    p.add_argument("--to", default=str(SNAPSHOTS))
    for name in ("job", "status"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=name == "job", default="")
        p.add_argument("--runs", default=str(G.RUNS))
        p.add_argument("--ledger", default=str(L.LEDGER))
    p = sub.choices["job"]
    p.add_argument("--config", required=True)
    p.add_argument("--main", default="", help="headline arm only: the snapshot without headlines")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--max-questions", type=int, default=0)
    a = ap.parse_args()
    return {"snapshot": snapshot, "job": job, "status": status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
