"""Final TUNE selection (Prompt 58): reads the five committed candidate reports and applies the registered rule
(``implied.qwen_test.select``, D-73) to write ``eval/qwen_test/selection.json``. Reads no truth.

    python select_final.py --cleared <40-hex sha> [--dry-run]

Per candidate (``eval/qwen_test/candidates.json``):
  C1     eval/qwen_train1/c1_tune_eval.json + eval/qwen_train1/c1_tune_inputs_freeze_v2.json (run files under
         --c1-root, E:\\priced-in-pc\\priced-in-ddata, where C1's relative paths point)
  C2..C5 eval/qwen_select/<id>_tune_eval.json + <id>_tune_inputs_freeze_v2.json, or a committed
         eval/qwen_select/<id>_not_run.json (tune_candidate.ps1 -RecordNotRun)
Refuses (exit 2) when a candidate has neither a committed report nor a committed not_run.json, when a file is not
committed, or when a report does not chain to its freeze, run manifest and data file by hash. Each candidate's TUNE rows
are re-read from its run's data file (hash-checked against the freeze); the rule then requires the same TUNE rows for
every candidate (hash of task_id, event_id, stratum, as_of, prompt, b, v12_p).
The looks log (review S1): it must be committed; for every evaluated candidate it must hold exactly one finished truth
read and one finished evaluate, found by hash, whose freeze, predictions, truth, record and report hashes equal those of
the committed report (``tunetruth.check_spent_look``); and no look in it may belong to anything else (for example a
retrained adapter, or a candidate recorded not_run). As before a look, HEAD must equal origin
(``candidate.check_guard_state``).
Review S2: the selection runs once. It refuses (also with --dry-run) when the log already holds a ``selection_written``
entry, whatever happened to selection.json. And it needs ``--cleared <full SHA>`` of a commit an independent review cleared,
with no code change since (``candidate.check_cleared``, as before a look): the rule (select.py) cannot be edited after the
five results are known.

The rule (select.py): metric TUNE mean KL(B) - KL(shrunk q); tie margin 0.005 nats -> fewer parameters, soft, Kalshi-
only, id; at most 5 configurations; teacher targets ineligible (D-69); futility vs B AND v1.2 (D-73.4); the D-74
sensitivity is recorded. Added here, descriptive only: each report's TUNE fallback rate and its per-stratum block (C1's
report has none). The selection is written once and logged in the looks log as "selection_written".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.distill import candidate as CD, tunetruth as TT  # noqa: E402
from implied.distill.manifest import sha256_file  # noqa: E402
from implied.qwen_test import select as S  # noqa: E402

CANDIDATES = ROOT / "eval" / "qwen_test" / "candidates.json"
COHORT = ROOT / "eval" / "signal_confirm" / "cohort.json"
OUT = ROOT / "eval" / "qwen_test" / "selection.json"
C1_ROOT = CD.C1_ROOT
tune_rows_sha256 = CD.tune_rows_sha256  # one definition, also used by the precheck (S4)


def files(cid: str) -> dict:
    if cid == "C1":
        return {"report": Path("eval/qwen_train1/c1_tune_eval.json"),
                "freeze": Path("eval/qwen_train1/c1_tune_inputs_freeze_v2.json"), "not_run": None}
    p = CD.paths(cid)
    return {"report": Path(p["report"]), "freeze": Path(p["freeze"]), "not_run": Path(p["not_run"])}


def _resolve(path, base) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(base) / p


def build_entry(cid: str, reg: dict, *, looks, root=ROOT, c1_root=C1_ROOT, committed=TT.require_committed) -> dict:
    """``looks``: the entries of the committed looks log."""
    f = {k: (None if v is None else Path(root) / v) for k, v in files(cid).items()}
    has_report, has_nr = f["report"].exists(), bool(f["not_run"] and f["not_run"].exists())
    if has_report and has_nr:
        raise S.SelectionRefused(f"{cid}: both a report and a not_run.json exist")
    if has_nr:
        committed([f["not_run"]])
        body = json.loads(f["not_run"].read_text(encoding="utf-8"))
        return {"candidate_id": cid, "status": "not_run", "reason": body.get("reason"),
                "not_run_sha256": sha256_file(f["not_run"])}
    if not has_report:
        raise S.SelectionRefused(f"{cid}: no committed report ({files(cid)['report']}) and no committed not_run.json")
    committed([f["report"], f["freeze"]])
    rep = json.loads(f["report"].read_text(encoding="utf-8"))
    frz = json.loads(f["freeze"].read_text(encoding="utf-8"))
    if rep.get("label") != TT.LABEL:
        raise S.SelectionRefused(f"{cid}: the report is not labelled {TT.LABEL!r}")
    ih = rep.get("input_hashes") or {}
    if ih.get("freeze_sha256") != sha256_file(f["freeze"]):
        raise S.SelectionRefused(f"{cid}: the report was not computed from {files(cid)['freeze']}")
    if frz.get("format") != TT.FREEZE_FORMAT:
        raise S.SelectionRefused(f"{cid}: freeze format {frz.get('format')}")
    base = c1_root if cid == "C1" else root
    man_path = _resolve(frz["main_manifest"], base)
    if sha256_file(man_path) != frz["main_manifest_sha256"]:
        raise S.SelectionRefused(f"{cid}: {man_path} is not the run manifest the freeze recorded")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man["adapter_sha256"] != frz["main_adapter_sha256"]:
        raise S.SelectionRefused(f"{cid}: adapter hash differs between the manifest and the freeze")
    try:
        CD.check_registered(cid, man, reg)
    except CD.CandidateRefused as e:
        raise S.SelectionRefused(str(e)) from e
    data = _resolve(man["config"]["data"], base)
    sha = sha256_file(data)
    if not (sha == frz["inputs"]["data_sha256"] == frz["inputs"]["tune_data_sha256"] == ih.get("data_sha256")
            == ih.get("tune_data_sha256") == man["data_sha256"]):
        raise S.SelectionRefused(f"{cid}: {data} does not match the freeze, report and manifest data hashes")
    try:
        runs = TT.check_spent_look(looks, TT.look_key(f["freeze"]), report=rep, report_sha256=sha256_file(f["report"]))
    except TT.LookRefused as e:
        raise S.SelectionRefused(f"{cid}: {e}") from e
    _, tune = CD.tune_rows_of(data)
    return {"candidate_id": cid, "status": "evaluated", "look_log_entries": [r["started"]["seq"] for r in runs], "run_manifest": man, "report": rep,
            "lambda_source": "train_oof" if len(frz.get("oof") or []) == TT.OOF_FOLDS else None,
            "tune_rows_sha256": tune_rows_sha256(tune), "tune_events": sorted({r["event_id"] for r in tune}),
            "report_sha256": sha256_file(f["report"]), "freeze_sha256": sha256_file(f["freeze"])}


def cohort_events(path=COHORT) -> set:
    return {e["event"] for e in json.loads(Path(path).read_text(encoding="utf-8"))["events"]}


def run(*, root=ROOT, candidates=CANDIDATES, cohort=COHORT, out=OUT, c1_root=C1_ROOT, log=None, dry_run=False,
        committed=TT.require_committed) -> dict:
    out = Path(out)
    if out.exists():
        raise S.SelectionRefused(f"{out} exists: the selection is written once")
    log = Path(log or TT.LOOKS_LOG)
    committed([log])
    looks = TT.log_read(log)
    done = [e["seq"] for e in looks if e.get("event") == "selection_written"]
    if done:
        raise S.SelectionRefused(f"the looks log already holds selection_written (entry {done}): the selection is written once, "
                                 "even if selection.json was removed")
    cands = S.load_candidates(candidates)
    reg = {c["id"]: c for c in cands["candidates"]}
    entries = [build_entry(cid, reg, looks=looks, root=root, c1_root=c1_root, committed=committed) for cid in reg]
    mine = [seq for e in entries for seq in e.get("look_log_entries", [])]
    other = [r["started"]["seq"] for r in TT.look_runs(looks) if r["started"]["seq"] not in mine]
    if other or len(set(mine)) != len(mine):
        raise S.SelectionRefused(f"the looks log holds looks that belong to no evaluated candidate (entries {other}) or to two "
                                 "candidates; needs a decision")
    res = S.select(cands, entries, cohort_events=cohort_events(cohort))
    ev = [e for e in entries if e["status"] == "evaluated"]
    res["descriptive"] = {
        "note": "not part of the rule: TUNE fallback rate (text mode falls back to b) and the per-stratum block",
        "tune_fallback_rate": {e["candidate_id"]: (e["report"].get("inputs_freeze") or {}).get("tune_fallback_rate")
                               for e in ev},
        TT.PER_STRATUM: {e["candidate_id"]: e["report"].get(TT.PER_STRATUM) or
                         "absent: this report predates the per-stratum block (see docs/build/QWEN_SELECT_TOOLING.md)"
                         for e in ev}}
    res["inputs"] = {e["candidate_id"]: {k: e[k] for k in ("report_sha256", "freeze_sha256", "look_log_entries")} if e["status"] ==
                     "evaluated" else {"not_run_sha256": e["not_run_sha256"]} for e in entries}
    res["candidates_sha256"] = sha256_file(candidates)
    text = json.dumps(res, indent=1, sort_keys=True)
    if not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
        TT.log_append(log, "selection_written", selection_file=str(out),
                      selection_sha256=sha256_file(out), selected=res["selected"],
                      inputs=res["inputs"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the selection; write and log nothing")
    ap.add_argument("--c1-root", default=C1_ROOT)
    ap.add_argument("--cleared", default="", help="full 40-hex SHA of the commit an independent review cleared (required, "
                    "also with --dry-run: a dry run shows the selection)")
    a = ap.parse_args(argv)
    try:
        CD.check_guard_state()
        CD.check_cleared(a.cleared)
        res = run(c1_root=a.c1_root, dry_run=a.dry_run)
    except (S.SelectionRefused, TT.TruthRefused, CD.CandidateRefused, FileNotFoundError, KeyError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 2
    print(json.dumps({k: res[k] for k in ("status", "selected", "tied_with_leader", "leader_metric", "not_run",
                                          "futility (D-73.4)", "sensitivity (D-74)")}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
