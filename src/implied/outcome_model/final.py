"""The one look at the test answers (plan, sections 7 and 10). Runs once, on purpose, and never by a queue.

What is scored is fixed before in ``docs/model/TEST_FREEZE.json`` (its text version is TEST_FREEZE.md)::

    {"dataset": "<snapshot>", "locked": "<the build's test_LOCKED folder>", "rows_test_sha256": ..., "scorer_commit": "<commit of this code>",
     "methods": {"T4": {"files": [{"path": ..., "sha256": ...} per seed], "calibration": null or {"coef", "intercept"},
                        "columns": [{"path", "sha256"}, ...] further forecasts of a regression, such as the baseline}, ...},
     "candidate": "T4", "p1_reference": "...", "p2_reference": "...", "candidate_is_average": false,
     "beside_p1": ["U3"] (optional: further methods the candidate is compared with, as description only)}

A forecast file has one ``{"row_id", "p"}`` a line, with p NOT clipped: a calibration is applied to it as it is, and only its output is
clipped to [0.01, 0.99] (amendment 5). The order of work: check the flag, the marker, the freeze and every
forecast file; write the marker; only then open the answers. If something breaks after the marker, repair only that and say so.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import calibrate, data as D
from .messages import clip
from .scoring import paired_interval, scores

__all__ = ["MARKER", "FLAG", "run", "verdict"]

MARKER = Path(r"E:\priced-in-pc\model_data\TEST_LOOK_TAKEN.json")
FLAG = "--this-is-the-one-look-at-the-test"


def _git(root, *args) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30).stdout.strip()


def _check_committed(freeze: Path, want_commit: str) -> None:
    root = freeze.resolve().parents[2]
    if _git(root, "status", "--porcelain", "--", str(freeze)) or not _git(root, "log", "-1", "--format=%H", "--", str(freeze)):
        raise SystemExit(f"{freeze} is not committed as it stands; the freeze comes before the look")
    here = "src/implied/outcome_model"
    if not want_commit or _git(root, "diff", "--name-only", want_commit, "HEAD", "--", here) or _git(root, "status", "--porcelain", "--", here):
        raise SystemExit("the scoring code is not the code of the frozen commit")


def _forecasts(m: dict, rows: list) -> tuple:
    """(p for each file as a list of arrays, hash check included)."""
    from implied.distill.manifest import sha256_file

    def read(f) -> list:
        if sha256_file(f["path"]) != f["sha256"]:
            raise SystemExit(f"{f['path']} is not the frozen file")
        with open(f["path"], encoding="utf-8") as h:
            got = {x["row_id"]: x["p"] for x in map(json.loads, h)}
        missing = [r["row_id"] for r in rows if got.get(r["row_id"]) is None]
        if missing:
            raise SystemExit(f"{f['path']}: {len(missing)} official test rows have no forecast; fill them by the plan's rule first")
        return [float(got[r["row_id"]]) for r in rows]

    more, cal = [read(f) for f in m.get("columns", [])], m.get("calibration")
    if more and not cal or cal and len(cal["coef"]) != 1 + len(more):
        raise SystemExit("the calibration does not fit the number of forecasts")
    return tuple(np.array([clip(v) for v in (calibrate.apply(cal, [p, *more]) if cal else p)]) for p in map(read, m["files"]))


def verdict(cand: tuple, r1: np.ndarray, r2: np.ndarray, y: np.ndarray, clusters: list, average: bool = False) -> dict:
    """P1 and P2 exactly as section 7 says. ``cand``: one forecast per seed; its error is the mean of the seeds' errors."""
    errs = [(p - y) ** 2 for p in cand]
    mean = np.mean(errs, axis=0)
    seeds = [float(np.mean(e - (r1 - y) ** 2)) for e in errs]
    p1 = paired_interval(mean - (r1 - y) ** 2, clusters)
    p1["seeds"], p1["holds"] = seeds, p1["hi"] < 0 and (average or all(s < 0 for s in seeds))
    p2 = paired_interval(mean - (r2 - y) ** 2, clusters)
    p2["tested"] = bool(p1["holds"])
    p2["holds"] = bool(p1["holds"] and p2["hi"] < 0)
    if not p1["holds"]:
        p2["label"] = "descriptive only, because P1 does not hold"
    return {"P1 training helps": p1, "P2 the model adds something": p2}


def planned_checks(cand: tuple, r1: np.ndarray, r2: np.ndarray, y: np.ndarray, rows: list, price: dict) -> dict:
    """The descriptive checks of section 7 and amendment 2, for both comparisons. They never change the verdict, but if the
    interval with clusters by series would change it, ``series_changes_the_verdict`` says so and the write-up must too."""
    import datetime as dt

    mean = np.mean([(p - y) ** 2 for p in cand], axis=0)
    week = [(dt.date.fromisoformat(r["deadline"]) - dt.date(2026, 9, 7)).days // 7 for r in rows]
    cluster, topic = [r["cluster_id"] for r in rows], np.array([r["topic"] for r in rows])
    # a cluster by series: rows that share a series or a cluster, joined until nothing changes
    root = {("c", c): ("c", c) for c in cluster}

    def find(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x

    for r in rows:
        root[find(("s", r["venue"], r["series"]))] = find(("c", r["cluster_id"]))
    series = [str(find(("c", c))) for c in cluster]
    middle = np.array([0.05 <= price.get(r["row_id"], -1) <= 0.95 for r in rows])
    out = {}
    for name, ref in (("P1", r1), ("P2", r2)):
        d = mean - (ref - y) ** 2

        def part(mask, d=d):
            return paired_interval(d[mask], [c for c, m in zip(cluster, mask) if m]) if mask.sum() > 1 else None

        main, by_series = paired_interval(d, cluster), paired_interval(d, series)
        out[name] = {"clusters by series": by_series, "clusters by calendar week": paired_interval(d, week),
                     "series_changes_the_verdict": (main["hi"] < 0) != (by_series["hi"] < 0),
                     "without elections": part(topic != "elections"), "market price between 0.05 and 0.95": part(middle),
                     "each topic with equal weight": float(np.mean([d[topic == t].mean() for t in sorted(set(topic))])),
                     "by topic (no claims)": {t: part(topic == t) for t in sorted(set(topic))},
                     "by days left (no claims)": {h: part(np.array([r["horizon_bucket"] == h for r in rows]))
                                                  for h in sorted({r["horizon_bucket"] for r in rows})}}
    has = np.array([r["row_id"] in price for r in rows])
    if has.any():
        q = np.array([price[r["row_id"]] for r, h in zip(rows, has) if h])
        out["yardstick"] = {"rows with a market price": int(has.sum()), "market": scores(q, y[has]),
                            "candidate on the same rows": float(mean[has].mean()),
                            "average distance from the price": float(np.mean([np.abs(p[has] - q).mean() for p in cand]))}
    return out


def run(freeze, flag: bool, *, marker=MARKER, check_git: bool = True) -> dict:
    freeze, marker = Path(freeze), Path(marker)
    if not flag:
        raise SystemExit(f"nothing was read. The test answers are looked at once; if that is really meant, add {FLAG}")
    if marker.exists():
        raise SystemExit(f"the look was already taken: {marker.read_text(encoding='utf-8')}")
    z = json.loads(freeze.read_text(encoding="utf-8"))
    if check_git:
        _check_committed(freeze, z.get("scorer_commit", ""))
    folder = Path(z["dataset"])
    if D.manifest_hash(folder, "rows_test.jsonl") != z["rows_test_sha256"]:
        raise SystemExit("the test rows are not the frozen ones")
    rows = D.primary(D.load_test_rows(folder))
    p = {name: _forecasts(m, rows) for name, m in z["methods"].items()}
    for k, n in [(k, z[k]) for k in ("candidate", "p1_reference", "p2_reference")] + [("beside_p1", n) for n in z.get("beside_p1", [])]:
        if n not in p:
            raise SystemExit(f"{k} {n!r} is not among the methods")
    if len(p[z["p1_reference"]]) != 1 or len(p[z["p2_reference"]]) != 1:
        raise SystemExit("a reference is one forecast")
    marker.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # from here on the look counts, whatever happens
    os.write(fd, json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "freeze": str(freeze)}).encode())
    os.fsync(fd)
    os.close(fd)

    from implied.distill.manifest import sha256_file

    path = Path(z["locked"]) / "labels_test.jsonl"
    if sha256_file(path) != D.manifest_hash(folder, "labels_test.jsonl"):
        raise SystemExit("the locked answers are not the file the manifest describes")
    with open(path, encoding="utf-8") as h:
        labels = {x["row_id"]: int(x["outcome"]) for x in map(json.loads, h)}
    y = np.array([labels[r["row_id"]] for r in rows], float)
    clusters = [r["cluster_id"] for r in rows]
    out = {"data": "TEST, the one look", "rows": len(rows), "clusters": len(set(clusters)),
           "scores": {n: [scores(q, y) for q in fs] for n, fs in p.items()},
           **verdict(p[z["candidate"]], p[z["p1_reference"]][0], p[z["p2_reference"]][0], y, clusters, bool(z.get("candidate_is_average")))}
    with open(Path(z["locked"]) / "yardstick_test.jsonl", encoding="utf-8") as h:
        price = {x["row_id"]: float(x["own_price"]) for x in map(json.loads, h) if x["own_price"] is not None}
    out["planned checks (descriptive)"] = planned_checks(p[z["candidate"]], p[z["p1_reference"]][0], p[z["p2_reference"]][0], y, rows, price)
    cand, base = np.mean([(q - y) ** 2 for q in p[z["candidate"]]], axis=0), (p[z["p2_reference"]][0] - y) ** 2
    out["candidate against (descriptive)"] = {n: paired_interval(cand - (p[n][0] - y) ** 2, clusters) for n in z.get("beside_p1", [])}
    out["every method minus the baseline (descriptive, many comparisons, no claims)"] = {
        n: paired_interval(np.mean([(q - y) ** 2 for q in fs], axis=0) - base, clusters) for n, fs in p.items() if n != z["p2_reference"]}
    write = freeze.with_name("TEST_RESULT.json")
    write.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out
