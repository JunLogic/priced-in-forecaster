"""Incremental, resumable GKG refresh into a NEW index snapshot (D-88.1).  ``python -m implied.news refresh --until <ISO>``.

* Downloads continuous 15-minute GKG slots from ``REFRESH_START`` (end of the frozen coverage) up to ``--until``,
  never beyond ``now - REFRESH_SAFETY_LAG``; ``--until`` in the future is refused.
* Same downloader as the frozen corpus (sequential, 1 request/s, SHA-256 + bytes + crawl stamp in a manifest), but the
  manifest is ``refresh_manifest.jsonl``: the frozen ``manifest.jsonl`` and ``index.sqlite`` are never opened for writing.
* Hard cap ``REFRESH_CAP_BYTES`` (10 GB) on the refreshed files; refuses to start / stops when E: would drop below 150 GB.
* The refreshed index is a NEW snapshot ``snapshots/<id>/index.sqlite`` (copy of the frozen index + the new files, whose
  first_seen is the file stamp as always), registered with its SHA-256; ``news-search --snapshot <id>`` queries it.
* Resumable: rerun the same command; finished slots are skipped and a finished snapshot is not rebuilt.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from . import config as C
from . import index as I
from . import manifest as M
from . import snapshot as S
from .download import Downloader, http_get
from .fastsearch import ensure_doc_table
from .leak import check_provenance, make_canaries
from .plan import PlanItem, parse_stamp, stamp_of
from .search import parse_as_of, search


def floor_slot(dt: datetime) -> datetime:
    dt = dt.astimezone(C.UTC)
    return dt.replace(minute=dt.minute - dt.minute % 15, second=0, microsecond=0)


def refresh_plan(start: datetime, until: datetime, stride: int = 1) -> list[PlanItem]:
    """Chronological slots with stamp + 15 min <= until (a slot whose window has ended)."""
    out, d, i = [], start, 0
    while d + C.SLOT <= until:
        st = stamp_of(d)
        out.append(PlanItem(st, C.GKG_URL.format(stamp=st), until.date().isoformat(), i, float(i)))
        d += C.SLOT * stride
        i += 1
    return out


def covered_until(plan: list[PlanItem], records: dict, stride: int = 1) -> Optional[datetime]:
    """End of the contiguous chronological prefix of plan slots that are final (ok or missing)."""
    end = None
    for it in plan:
        r = records.get(it.name)
        if not r or r.get("status") not in ("ok", "missing"):
            break
        end = parse_stamp(it.stamp) + C.SLOT * stride
    return end


def _snapshot_id(cov: datetime) -> str:
    return "refresh-" + cov.strftime("%Y%m%dT%H%MZ")


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def refresh_leak_check(con, manifest: dict, root: Path, start: datetime, cov: datetime, *, n_canary: int = 3,
                       min_df: int = 5, window_hours: float = 12.0, log=lambda *_: None) -> dict:
    """Hard checks on the refreshed part: R1 every document's first_seen == its file stamp, inside [start, cov) for
    refreshed files and < cov overall; R2 provenance sample (file hash == manifest, URL inside the raw zip);
    R3 canaries: terms found only AFTER an as-of inside the refreshed range are never returned for that as-of
    (and are returned later, so the canary is live); R4 no returned hit at/after as_of for title queries."""
    t0 = time.time()
    log("leak check: file stamps of the refreshed documents")
    t_start, t_cov = int(start.timestamp()), int(cov.timestamp())
    rows = con.execute("SELECT stamp, first_seen FROM docs WHERE stamp >= ?", (stamp_of(start),)).fetchall()
    bad_stamp = [r for r in rows if int(parse_stamp(r[0]).timestamp()) != r[1] or not (t_start <= r[1] < t_cov)]
    bad_manifest = [r[0] for r in rows if manifest.get(f"{r[0]}.gkg.csv.zip", {}).get("crawl_stamp") != r[0]]
    n_after = con.execute("SELECT count(*) FROM docs WHERE first_seen >= ?", (t_cov,)).fetchone()[0]
    prov = check_provenance(con, root, manifest, n=60, seed=1, min_stamp=stamp_of(start))
    span = (t_cov - t_start) / 3600.0
    window_hours = min(window_hours, span / 4.0)  # short refreshes (smoke) still get canaries
    leaks, dead, tested, r4_bad, r4_n = [], 0, 0, 0, 0
    for i in range(n_canary):
        if span < 2 * window_hours:
            break
        log(f"leak check: as-of {i + 1}/{n_canary}, {time.time() - t0:.0f}s")
        as_of = start + timedelta(hours=window_hours + i * max(1.0, (span - 2 * window_hours) / max(1, n_canary)))
        later = as_of + timedelta(hours=window_hours)
        for t in make_canaries(con, as_of, window_days=window_hours / 24.0, n=3, min_df=min_df):
            tested += 1
            if search(con, t, as_of, 5):
                leaks.append((as_of.isoformat(), t))
            if not search(con, t, later, 5):
                dead += 1
        # R4: titles of documents first seen shortly after as_of, used as queries, must never come back at as_of
        for (title,) in con.execute("SELECT title FROM docs WHERE first_seen >= ? AND title != '' LIMIT 20",
                                    (int(as_of.timestamp()),)):
            for h in search(con, title, as_of, 10):
                r4_n += 1
                if parse_stamp(h.first_seen.replace("-", "").replace(":", "").replace("T", "").replace("Z", "")) >= as_of:
                    r4_bad += 1
    out = {"R1_docs_checked": len(rows), "R1_bad_stamp": len(bad_stamp), "R1_bad_manifest": len(bad_manifest),
           "R1b_docs_at_or_after_covered_until": n_after, "R2_provenance_bad": prov["H3_count"],
           "R2_docs_checked": prov["H3_docs_checked"], "R3_canaries_tested": tested, "R3_leaks": len(leaks),
           "R3_not_live": dead, "R4_hits_checked": r4_n, "R4_hits_at_or_after_asof": r4_bad}
    out["HARD_PASS"] = (out["R1_bad_stamp"] == 0 and out["R1_bad_manifest"] == 0 and n_after == 0
                        and out["R2_provenance_bad"] == 0 and out["R3_leaks"] == 0 and r4_bad == 0)
    log(f"leak check: done in {time.time() - t0:.0f}s, HARD_PASS {out['HARD_PASS']}")
    return out


def build_snapshot(root: Path, cov: datetime, start: datetime, *, min_free: int, free_fn: Callable[[Path], int],
                   canary_min_df: int = 5, log=print) -> dict:
    """Copy the frozen index to a new snapshot (resumable), index the refreshed files with stamp < cov, register it."""
    root = Path(root)
    sid = _snapshot_id(cov)
    sdir = S.snapshots_dir(root) / sid
    if S.meta_path(sid, root).exists():
        log(f"snapshot {sid} already complete; not rebuilt")
        ensure_doc_table(S.index_path(sid, root))  # a snapshot made before this file existed
        return {"snapshot_id": sid, "status": "exists", **S.snapshot_meta(sid, root)}
    base = S.register_frozen(root)
    frozen_ix = root / S.INDEX_NAME
    sdir.mkdir(parents=True, exist_ok=True)
    new_ix = sdir / S.INDEX_NAME
    if not new_ix.exists():
        need = frozen_ix.stat().st_size + C.RESERVE_BYTES
        if free_fn(root) - need < min_free:
            return {"snapshot_id": sid, "status": "refused_disk"}
        log(f"snapshot {sid}: copy the frozen index ({frozen_ix.stat().st_size / 1e9:.1f} GB)")
        tmp = sdir / "index.sqlite.copying"
        shutil.copyfile(frozen_ix, tmp)  # read-only use of the frozen index
        tmp.replace(new_ix)
    # snapshot manifest = frozen manifest lines + refreshed lines with stamp < cov (hashed, so the snapshot is reproducible)
    frozen_recs = M.load(root / "manifest.jsonl")
    ref_recs = {k: v for k, v in M.load(root / C.REFRESH_MANIFEST).items()
                if v["status"] in ("ok", "missing") and parse_stamp(v["stamp"]) < cov}
    mpath = sdir / "manifest.jsonl"
    with open(mpath, "w", encoding="utf-8") as f:
        for r in sorted(list(frozen_recs.values()) + list(ref_recs.values()), key=lambda r: r["stamp"]):
            f.write(json.dumps(r, sort_keys=True) + "\n")
    res = I.build(root, new_ix, manifest_path=mpath, log=log)
    if res["refused"]:
        return {"snapshot_id": sid, "status": "index_refused", "refused": res["refused"]}
    log(f"snapshot {sid}: {res['n_docs']} documents; document table file")
    ensure_doc_table(new_ix)  # before the leak check: it searches about 80 times
    con = I.connect(new_ix, readonly=True)
    leak = refresh_leak_check(con, M.load(mpath), root, start, cov, min_df=canary_min_df, log=log)
    n_docs = con.execute("SELECT count(*) FROM docs").fetchone()[0]
    con.close()
    log(f"snapshot {sid}: hash the index")
    meta = {"snapshot_id": sid, "index_file": S.INDEX_NAME, "index_sha256": S.sha256_file(new_ix),
            "index_bytes": new_ix.stat().st_size, "manifest_sha256": S.sha256_file(mpath),
            "base": {"snapshot_id": base["snapshot_id"], "index_sha256": base["index_sha256"]},
            "covered_from": _iso(start), "covered_until": _iso(cov),
            "refresh_files_ok": sum(1 for r in ref_recs.values() if r["status"] == "ok"),
            "refresh_files_missing": sum(1 for r in ref_recs.values() if r["status"] == "missing"),
            "refresh_bytes": M.total_bytes(ref_recs.values()), "n_docs": n_docs, "leak_check": leak,
            "created_at": _iso(datetime.now(C.UTC)),
            "note": "refreshed snapshot; documents on/after 2026-12-01 are NOT training data (D-49)"}
    if not leak["HARD_PASS"]:
        (sdir / "LEAK_CHECK_FAILED.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return {"snapshot_id": sid, "status": "leak_check_failed", "leak_check": leak}
    S._write_json_atomic(S.meta_path(sid, root), meta)
    return {"status": "built", **meta}


def run_refresh(root: Path, until: datetime, *, now: Optional[datetime] = None, stride: int = 1,
                cap_bytes: int = C.REFRESH_CAP_BYTES, min_free: int = C.MIN_FREE_BYTES,
                fetch=http_get, sleep=time.sleep, spacing: float = C.SPACING_S,
                free_fn: Optional[Callable[[Path], int]] = None, max_files: Optional[int] = None,
                build: bool = True, start: datetime = C.REFRESH_START, lag: timedelta = C.REFRESH_SAFETY_LAG,
                canary_min_df: int = 5, reserve: int = C.RESERVE_BYTES, log=print) -> dict:
    root = Path(root)
    now = (now or datetime.now(C.UTC)).astimezone(C.UTC)
    until = until.astimezone(C.UTC)
    free_fn = free_fn or (lambda p: shutil.disk_usage(p).free)
    if until > now:
        return {"status": "refused_future", "until": _iso(until), "now": _iso(now)}
    eff = floor_slot(min(until, now - lag))
    if eff <= start + C.SLOT:
        return {"status": "refused_empty", "effective_until": _iso(eff)}
    if free_fn(root) - reserve < min_free:
        return {"status": "refused_disk", "free_gb": free_fn(root) / 1e9}
    frozen_names = set(M.load(root / "manifest.jsonl"))
    plan = [p for p in refresh_plan(start, eff, stride) if p.name not in frozen_names]  # never refetch a frozen file
    dl = Downloader(root, plan, cap_bytes=cap_bytes, min_free=min_free, spacing=spacing, fetch=fetch, sleep=sleep,
                    free_fn=free_fn, max_files=max_files, reserve=reserve, manifest_name=C.REFRESH_MANIFEST,
                    log_name="refresh.log", lock_name="refresh.lock", stop_name="REFRESH_STOP")
    summary = dl.run()
    summary["effective_until"] = _iso(eff)
    if summary["status"] == "locked":
        return summary
    recs = M.load(root / C.REFRESH_MANIFEST)
    cov = covered_until(plan, recs, stride) if plan else None
    summary["covered_until"] = _iso(cov) if cov else None
    if build and cov and cov > start:
        summary["snapshot"] = build_snapshot(root, cov, start, min_free=min_free, free_fn=free_fn,
                                             canary_min_df=canary_min_df, log=log)
    return summary


def cli_main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import contextlib
    import sys
    ap = argparse.ArgumentParser(prog="python -m implied.news refresh", description=__doc__.split("\n")[0])
    ap.add_argument("--until", required=True, help="ISO UTC time; clamped to now minus the safety lag; future refused")
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--cap-gb", type=float, default=C.REFRESH_CAP_BYTES / 1e9)
    ap.add_argument("--stride", type=int, default=1, help="1 = every 15-minute slot, 4 = hourly")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--spacing", type=float, default=C.SPACING_S)
    ap.add_argument("--no-index", action="store_true", help="download only; build the snapshot on a later run")
    a = ap.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):  # RR6-M1: standard output is ONE JSON object; pilot_day.ps1 parses it
        out = run_refresh(Path(a.root), parse_as_of(a.until), stride=a.stride, cap_bytes=int(a.cap_gb * 1e9),
                          max_files=a.max_files, spacing=a.spacing, build=not a.no_index)
    print(json.dumps(out, indent=1, default=str))
    ok = out["status"] in ("complete", "cap", "stopped", "max_files", "locked")
    snap = out.get("snapshot")
    return 0 if ok and (not snap or snap.get("status") in ("built", "exists")) else 2
