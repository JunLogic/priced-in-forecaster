"""Select targets of a snapshot, label their clues, run the frozen arms, append to the hash-chained log.

    python scripts/live/forecast.py [--snapshot ID] [--limit N] [--arms HP,HP0] [--no-llm]

``--no-llm`` logs only the arms that need no labels (B, P0). With the LLM arms the pair labeller (Haiku, labels-v1
compact) and the frozen HP/HP0 prompts run through the headless ``claude -p`` pattern: detached-safe, resumable (rerun to
continue), usage limits slept out in 30-minute steps. This script is a weekly job and spends the user's Claude quota.
Never opens pm.db, kalshi.db or feeds.db.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

import implied  # noqa: E402
from implied.confirm import frozen, runner  # noqa: E402
from implied.data.models import from_ts  # noqa: E402
from implied.live import HORIZON_DAYS, LIVE_DB, arms as arms_mod, db, pipeline, select  # noqa: E402

RUNS = ROOT / "runs" / "live"


def say(text: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / "forecast.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    print(line, flush=True)


def latest_snapshot(con) -> str:
    r = con.execute("SELECT snapshot_id FROM snapshots ORDER BY snapshot_id DESC LIMIT 1").fetchone()
    if not r:
        raise SystemExit("STOP: live.db has no snapshot")
    return r[0]


def run(argv=None, *, call=None, label_call=None, sleep=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot")
    ap.add_argument("--db", default=LIVE_DB)
    ap.add_argument("--limit", type=int, default=select.PER_SNAPSHOT, help="targets for this snapshot (cap 300)")
    ap.add_argument("--arms", default="HP,HP0", help="LLM arms to run, comma separated")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--exclude-d54", action="store_true", help="drop D-54-listed events (OFF by default, D-70)")
    args = ap.parse_args(argv)
    assert Path(implied.__file__).resolve().is_relative_to(ROOT), implied.__file__
    llm_arms = tuple(a for a in args.arms.split(",") if a) if not args.no_llm else ()
    if any(a not in frozen.ARMS for a in llm_arms):
        raise SystemExit(f"STOP: unknown arm in {llm_arms}")
    arms_mod.check_v12_frozen(ROOT)
    con = db.connect(args.db)
    sid = args.snapshot or latest_snapshot(con)
    snap = db.snapshot_row(con, sid)
    as_of, seed = snap["as_of"], select.seed_for(snap["as_of"])
    run_dir = RUNS / sid
    run_dir.mkdir(parents=True, exist_ok=True)
    eng = pipeline._engine()
    with eng.Lock(str(RUNS / "forecast.lock")):
        rows = db.snapshot_markets(con, sid)
        worlds = pipeline.build_worlds(rows, as_of)
        have = [dict(r) for r in con.execute("SELECT * FROM targets WHERE snapshot_id = ? ORDER BY rank", (sid,))]
        by_id = {r["market_id"]: r for r in rows}
        if have:
            targets = [{**by_id[t["market_id"]], **t} for t in have]
            funnel = None
            say(f"{sid}: targets exist ({len(targets)}); reused")
        else:
            targets, funnel = select.select_targets(rows, as_of, cap=args.limit, seed=seed, exclude_d54=args.exclude_d54)
            say(f"{sid}: funnel {json.dumps(funnel)}")
        built = pipeline.build_all(worlds, targets, as_of, seed)
        if not have:
            with con:
                con.executemany("INSERT INTO targets VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
                    (sid, t["market_id"], t["venue"], t["event_id"], t["rank"], t["deadline"], t["deadline_source"],
                     t["price"], t["volume"], built[t["market_id"]]["task"].stratum,
                     int(built[t["market_id"]]["task"].stratum == "hidden-event")) for t in targets])
        b = arms_mod.load_b()
        ver = arms_mod.versions(b)
        strata = {t["market_id"]: built[t["market_id"]]["task"].stratum for t in targets}
        base = {t["market_id"]: arms_mod.base_rate(b, t["venue"], strata[t["market_id"]]) for t in targets}
        out: dict = {"B": {}, "P0": {}, "V12": {}, "HP": {}, "HP0": {}}  # arm -> {market: (p, fallback, provenance)}
        for t in targets:
            m = t["market_id"]
            out["B"][m] = (base[m], 0, {"stratum": strata[m]})
            out["P0"][m] = (min(max(t["price"], 0.01), 0.99), 0, {"price": t["price"]})
        info = {"targets": len(targets), "per_venue": {v: sum(t["venue"] == v for t in targets) for v in worlds}}
        if llm_arms:
            lab = pipeline.label_pairs(built, worlds, as_of, run_dir, call_fn=label_call, say=say, sleep=sleep)
            if lab["left"]:
                say(f"{lab['left']} pairs are still unlabelled; the arms that need labels use what is complete")
            with con:
                con.executemany("INSERT OR IGNORE INTO clues VALUES (?,?,?,?,?,?,?,?,?)",
                                pipeline.clue_table(built, lab["rows"], sid))
            info["labelling"] = {k: lab[k] for k in ("pairs", "groups", "left")}
            rows_llm = pipeline.clue_rows(built, worlds, lab["rows"], as_of)
            info["targets_with_complete_labels"] = len(rows_llm)
            for m, (p, fb) in pipeline.v12_predictions(built, worlds, rows_llm).items():
                out["V12"][m] = (min(max(p, 0.001), 0.999), int(fb), {"clues": len(rows_llm[m]["clues"])})
            if rows_llm:
                cfg = {"snapshot_id": sid, "manifest_sha256": snap["manifest_sha256"], "arms": list(llm_arms),
                       "prompt_version": frozen.PROMPT_VERSION, "model": frozen.MODEL, "effort": frozen.EFFORT,
                       "tasks": sorted(rows_llm), "versions": {a: ver[a][0] for a in llm_arms}}
                caller = call or runner.CliCaller(run_dir)
                preds = pipeline.llm_run(rows_llm, base, llm_arms, run_dir, caller, cfg, seed, say=say, sleep=sleep)
                for arm, d in preds.items():
                    for m, v in d.items():
                        out[arm][m] = (v["p"], int(v["fallback"]), {k: v[k] for k in ("batch", "position", "batch_size")})
        logged = {(r[0], r[1], r[2]) for r in con.execute(
            "SELECT snapshot_id, market_id, arm_version FROM forecast_log WHERE snapshot_id = ?", (sid,))}
        new = []
        for arm in ("B", "P0", "V12", "HP", "HP0"):
            for t in targets:
                m = t["market_id"]
                if m not in out[arm] or (sid, m, ver[arm][0]) in logged:
                    continue
                p, fb, prov = out[arm][m]
                new.append({"snapshot_id": sid, "snapshot_sha256": snap["manifest_sha256"], "venue": t["venue"],
                            "market_id": m, "as_of": as_of, "as_of_utc": from_ts(as_of), "horizon_days": float(HORIZON_DAYS),
                            "arm": arm, "arm_version": ver[arm][0], "p": float(p), "fallback": int(fb),
                            "provenance": json.dumps(prov, sort_keys=True)})
        stored = db.append_forecasts(con, new)
        check = db.verify_chain(con)
        head = db.record_head(con, time.strftime("%Y-%m-%d", time.gmtime()))
        (RUNS).mkdir(parents=True, exist_ok=True)
        (RUNS / "CHAIN_HEAD.txt").write_text(
            f"{head['day']} seq {head['seq']} head {head['head']}\n", encoding="utf-8", newline="\n")
        info.update(rows_appended=len(stored), by_arm={a: sum(r["arm"] == a for r in stored) for a in out},
                    chain=check, head=head, versions={a: v[0] for a, v in ver.items()}, funnel=funnel)
        say(json.dumps(info, indent=1, default=str))
        (run_dir / "forecast_summary.json").write_text(json.dumps(info, indent=1, default=str) + "\n", encoding="utf-8")
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    sys.exit(run())
