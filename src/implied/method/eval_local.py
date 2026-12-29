"""``eval-local``: score a local model on a FROZEN question set against stored B records (WS-8d). Inference only, no training.

    python -m implied.method eval-local freeze --name N --bank <bank folder> --b <B batch folder> --mode hidden_price --out set.json
    python -m implied.method eval-local run --set set.json --endpoint http://127.0.0.1:11434 --model qwen3:8b --batch <name>
                                            --root <folder> [--max-runs N] [--resume] [--score-only]

**freeze** writes one small file: the bank and its files' SHA-256s, the task ids that B was asked in one mode, B's batch with
the SHA-256 of its records, and the news snapshot B used. It holds no price and no q. Refused: anything inside the sealed
store (confirm stream), a bank that fails ``check_bank``, a B batch that is not the comparison arm with a registered snapshot, a B
batch whose records name more than one model (a fallback). Forecast mode is not offered: its questions have no price to score on.

**run** checks every hash again, then runs three existing commands on the set: ``run-local`` (the comparison arm: the same
tools, limits and news snapshot as B), ``leak-scan`` on the new batch, and the scorer on both arms. The report gives the paired
difference KL(local) - KL(B) on the tasks both answered without a leak flag, with the cluster-bootstrap 95% CI of
the pilot's rules (``scoring.paired``: no interval under 20 clusters), both arms' L1 and coverage. It is an ESTIMATE next to
the pilot's 0.03-nat reference line, never a pass or fail (D-90.3). The report starts with how many of the set's tasks each arm
answered: a difference on few common tasks says little. A local model without one valid record gets a report that says "0 of n".
The local batch must have B's arm, method version, skill text and deny list, and the model named on the command line.
**So it cannot use the pilot's B records yet**: those are method-v0.6 (commit fb153fb, which has no ``eval-local``), this code is
method-v0.7. Allowing that difference would compare two methods; it is a decision for the architecture chat, not a flag here.

A frozen set is older than the runner's age limit by design, so that limit is off here (``as_of_lag_s`` in the report gives the
lag). The tools cut at as_of: news first seen before it, base rates and release days before it, Kalshi results settled by it and no
Kalshi market listed after it. One gap stays: the Kalshi SERIES list has no dates, so a series created after as_of can show up by
name in a search. The MODEL may still have been trained on data
after as_of, so a model with a later cutoff than the set's as_of cannot be judged on it: ``run`` needs ``--model-cutoff`` and
refuses a set that is not later. Records of this command are evaluation data and never a training target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["EVAL_VERSION", "REFERENCE_NATS", "SetError", "freeze", "load_set", "compare", "main"]

EVAL_VERSION = "eval-local-v0.2"
REFERENCE_NATS = 0.03
MODES = ("hidden_price", "stale_anchor")
SAME = ("arm", "method_version", "skill_sha256", "denylist_version")      # a local batch must match B's in these


class SetError(ValueError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def _open_only(*paths) -> None:
    from . import seal
    root = seal.sealed_root().resolve()
    for p in paths:
        if Path(p).resolve().is_relative_to(root):
            raise SetError(f"{Path(p).name} is in the sealed store: the confirm stream is never an eval-local set")


def _bank_files(bank: Path) -> dict:
    files = [p for d in ("tasks", "targets") for p in sorted((bank / d).glob("*.jsonl"))]
    return {p.relative_to(bank).as_posix(): _sha(p) for p in files}


def _batch_files(batch: Path) -> str:
    """One SHA-256 over B's settings, records, statuses and transcripts (what the leak scan and the coverage read)."""
    files = [batch / "batch.json", batch / "records.jsonl",
             *sorted(p for p in batch.glob("*/*") if p.is_file() and p.suffix in (".json", ".jsonl"))]
    return hashlib.sha256("".join(f"{p.relative_to(batch).as_posix()} {_sha(p)}\n" for p in files).encode()).hexdigest().upper()


def _one_model(records: list, runner_id: str, who: str) -> None:
    from .scoring import arm_of
    got = sorted({arm_of(r) for r in records if r.log.runner_id == runner_id})
    if len(got) > 1:
        raise SetError(f"{who}'s records name {len(got)} models ({got}): they are not one arm")


def freeze(name: str, bank, b_batch, mode: str) -> dict:
    """The content of a set file."""
    from .runners.prompts import load_tasks
    from .scoring import TargetIndex, load_batches, load_records
    if mode not in MODES:
        raise SetError(f"mode {mode!r} cannot be scored here: {MODES}")
    bank, b_batch = Path(bank).resolve(), Path(b_batch).resolve()
    _open_only(bank, b_batch)
    TargetIndex.load([bank])                                    # raises when the bank fails its check
    cfg = json.loads((b_batch / "batch.json").read_text(encoding="utf-8")).get("config") or {}
    snap = cfg.get("news_snapshot") or {}
    if cfg.get("arm") != "comparison" or not snap.get("id"):
        raise SetError("B's batch must be the comparison arm with a registered news snapshot (equal tools, D-88.1)")
    have = {t["task_id"]: t for t in load_tasks([bank]) if t["mode"] == mode}
    ids = sorted(i for i, t in load_batches([b_batch])[0]["tasks"].items() if t["mode"] == mode)
    if not ids or set(ids) - set(have):
        raise SetError(f"B was asked {len(ids)} {mode} tasks; {len(set(ids) - set(have))} of them are not in the bank")
    _one_model([r for r in load_records([b_batch / "records.jsonl"])[0] if r.record_id.split("|")[0] in ids], cfg.get("runner_id"), "B")
    return {"eval_version": EVAL_VERSION, "name": name, "mode": mode, "task_ids": ids,
            "as_of": sorted({have[i]["as_of"] for i in ids}),
            "bank": {"path": str(bank), "files": _bank_files(bank)},
            "b": {"path": str(b_batch), "records_sha256": _sha(b_batch / "records.jsonl"),
                  "files_sha256": _batch_files(b_batch), "model": cfg.get("model"), "config": {k: cfg.get(k) for k in SAME},
                  "runner_id": cfg.get("runner_id"), "runner_version": cfg.get("runner_version"),
                  "method_version": cfg.get("method_version")},
            "news_snapshot": {"id": snap["id"], "sha256": snap.get("sha256")}}


def _has_lines(p: Path) -> bool:
    return p.is_file() and bool(p.read_text(encoding="utf-8").strip())


def load_set(path) -> dict:
    """A set file whose bank and B records are still the frozen ones."""
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if d.get("eval_version") != EVAL_VERSION or d.get("mode") not in MODES:
        raise SetError(f"{path} is not an {EVAL_VERSION} set")
    bank, b = Path(d["bank"]["path"]), Path(d["b"]["path"])
    _open_only(bank, b)
    if _bank_files(bank) != d["bank"]["files"]:
        raise SetError(f"the bank {bank} changed after the freeze")
    if _sha(b / "records.jsonl") != d["b"]["records_sha256"]:
        raise SetError(f"B's records in {b} changed after the freeze")
    if _batch_files(b) != d["b"]["files_sha256"]:
        raise SetError(f"B's batch {b} changed after the freeze (settings, statuses or transcripts)")
    return d


def compare(set_: dict, local_batch, local_leaks, b_leaks, now: Optional[str] = None, boots: int = 2000) -> dict:
    """The paired report of a finished local batch against B."""
    from . import scoring as sc
    local_batch, b = Path(local_batch), Path(set_["b"]["path"])
    ids = set(set_["task_ids"])
    records, bad = sc.load_records([b / "records.jsonl", local_batch / "records.jsonl"])
    records = [r for r in records if r.record_id.split("|")[0] in ids]
    _one_model(records, set_["b"]["runner_id"], "B")
    batches = sc.load_batches([b, local_batch])
    for x in batches:
        x["tasks"] = {k: v for k, v in x["tasks"].items() if k in ids}
    rep = sc.score(records, sc.TargetIndex.load([Path(set_["bank"]["path"])]), set_["mode"], sc.load_leaks([b_leaks, local_leaks]),
                   {}, sc.parse_now(now), False, boots, batches=batches)
    arms = {r.log.runner_id: sc.arm_of(r) for r in records}
    b_arm = arms.get(set_["b"]["runner_id"])
    mine = {sc.arm_of(r) for r in records if r.log.runner_id != set_["b"]["runner_id"]}
    if len(mine) > 1:
        raise SetError(f"the local batch holds {len(mine)} arms: {sorted(mine)}")
    out = {"eval_version": EVAL_VERSION, "set": set_["name"], "mode": set_["mode"], "n_tasks": len(ids), "b_arm": b_arm,
           "local_arm": next(iter(mine)) if len(mine) == 1 else None, "invalid_records": bad, "reference_nats": REFERENCE_NATS,
           "answered": {"b": _answered(records, b_arm), "local": _answered(records, next(iter(mine), None))},
           "runner_versions": {"b": set_["b"].get("runner_version"), "local": _config(local_batch).get("runner_version")},
           "paired": {}, "arms": {a: {layer: {"coverage": x["coverage"], "primary": x["primary"]} for layer, x in ls.items()}
                                  for a, ls in rep["arms"].items()}, "score": rep}
    for layer, pairs in (rep.get("paired") or {}).items():
        for key, p in pairs.items():
            first, _, second = key.partition(" vs ")
            if {first, second} != {b_arm, out["local_arm"]}:
                continue
            flip = first == b_arm                               # report local minus B, whatever the sort order gave
            ci = p.get("ci95")
            out["paired"][layer] = {
                "diff": None if p["diff"] is None else (-p["diff"] if flip else p["diff"]),
                "ci95": None if not ci else ([-ci[1], -ci[0]] if flip else list(ci)),
                "loss": p["loss"], "n_common_tasks": p["n_common_tasks"], "n_clusters": p["n_clusters"], "label": p["label"]}
    return out


def _config(batch: Path) -> dict:
    p = Path(batch) / "batch.json"
    return (json.loads(p.read_text(encoding="utf-8")).get("config") or {}) if p.is_file() else {}


def _answered(records: list, arm: Optional[str]) -> int:
    from .scoring import arm_of
    return len({r.record_id.split("|")[0] for r in records if arm_of(r) == arm})


def to_markdown(rep: dict) -> str:
    v = rep["runner_versions"]
    L = [f"# eval-local: {rep['local_arm']} against {rep['b_arm']} on {rep['set']} ({rep['mode']}, {rep['n_tasks']} tasks)", "",
         f"An estimate, not a pass/fail test. Reference line: {rep['reference_nats']} nats. Positive = B is better.", "",
         *([f"**The runner versions differ** (B {v['b']}, local {v['local']}): the tools may not be the same. Read the notes in "
            "`runners/__init__.py` before comparing.", ""] if v["b"] != v["local"] else []),
         "| arm | tasks asked | valid records | L1 failures | scored | layer |", "|---|---|---|---|---|---|",
         *(f"| {a} | {c.get('tasks_asked')} | {c.get('n_records')} | {c.get('n_l1_fail')} | {c.get('n_scored')} | {layer} |"
           for a, ls in sorted(rep["arms"].items()) for layer, c in ((k, x["coverage"]) for k, x in ls.items())),
         *([] if rep["answered"]["local"] else [f"| the local model | {rep['n_tasks']} | 0 of {rep['n_tasks']} | - | 0 | - |"]), "",
         f"Lines that are no valid record: {len(rep['invalid_records'])}.", "",
         "| layer | loss | local - B | 95% CI | common tasks | clusters | note |", "|---|---|---|---|---|---|---|"]
    for layer, p in rep["paired"].items():
        ci = "no interval" if not p["ci95"] else f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"
        d = "no common task" if p["diff"] is None else f"{p['diff']:+.4f}"
        L.append(f"| {layer} | {p['loss']} | {d} | {ci} | {p['n_common_tasks']} | {p['n_clusters']} | {p['label']} |")
    if not rep["paired"]:
        L.append("| - | - | no common task | - | 0 | 0 | nothing to compare |")
    return "\n".join(L) + "\n"


def _check_local(s: dict, cfg: dict, model: str) -> None:
    """The local batch used B's tools, snapshot, skill and deny list, and the model the caller names."""
    if (cfg.get("news_snapshot") or {}).get("sha256") != s["news_snapshot"]["sha256"]:
        raise SetError("the local batch used another news snapshot than B")
    off = [f"{k}: {cfg.get(k)!r}, B has {s['b']['config'].get(k)!r}" for k in SAME if cfg.get(k) != s["b"]["config"].get(k)]
    if cfg.get("model") != model:
        off.append(f"model: {cfg.get('model')!r}, the command says {model!r}")
    if off:
        raise SetError(f"the local batch is not comparable with B ({'; '.join(off)})")


def _run(a: argparse.Namespace) -> int:
    from . import leak
    from .runners import local
    from .version import METHOD_VERSION
    s = load_set(a.set)
    if a.max_runs is not None and a.max_runs < 1:
        raise SetError("--max-runs must be at least 1")
    if not a.score_only and s["b"]["config"]["method_version"] != METHOD_VERSION:
        raise SetError(f"B ran {s['b']['config']['method_version']}, this code is {METHOD_VERSION}: run it from B's commit")
    cutoff = date.fromisoformat(a.model_cutoff)
    if any(date.fromisoformat(x[:10]) <= cutoff for x in s["as_of"]):
        raise SetError(f"the set's as_of {s['as_of'][0]} is not after the model's cutoff {cutoff}: it could know the answers")
    out = Path(a.root) / a.batch
    _open_only(out)
    bank, b = s["bank"]["path"], Path(s["b"]["path"])
    if out.resolve() == b.resolve():
        raise SetError("--batch is B's own batch")
    if not a.score_only:
        argv = ["--tasks", bank, "--task-ids", *s["task_ids"], "--batch", a.batch, "--root", a.root, "--model", a.model,
                "--base-url", a.endpoint, "--api", "ollama", "--arm", "comparison", "--news-snapshot", s["news_snapshot"]["id"],
                "--no-repair", "--max-age-h", "0", "--max-runs",
                str(a.max_runs or 2 * len(s["task_ids"]))]      # one spare run per task, for a fault
        code = local.main(argv + (["--resume"] if a.resume else []))
        if code:
            return code
    _check_local(s, json.loads((out / "batch.json").read_text(encoding="utf-8"))["config"], a.model)
    leaks = {}
    for tag, folder in (("b", b), ("local", out)):
        leaks[tag] = out / f"eval_leaks_{tag}.json"
        if tag == "local" and not _has_lines(folder / "records.jsonl"):        # no record at all: nothing to scan
            (folder / "records.jsonl").touch()
            leaks[tag].write_text(json.dumps({"records": []}), encoding="utf-8")
            continue
        if leak.main([str(folder), "--targets", bank, "--out", str(leaks[tag])]) == 2:
            return 2
    rep = compare(s, out, leaks["local"], leaks["b"])
    rep["model_cutoff"], rep["set_sha256"] = a.model_cutoff, _sha(a.set)
    (out / "eval_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md = to_markdown(rep)
    (out / "eval_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0 if any(p["n_common_tasks"] for p in rep["paired"].values()) else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``eval-local``: 0 a comparison was made, 1 no common task (the report is written), 2 refused or a usage error; codes 3 to 5
    come from ``run-local`` (5 = the run cap is reached: go on with ``--resume`` and a larger ``--max-runs``)."""
    ap = argparse.ArgumentParser(prog="python -m implied.method eval-local", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    for x in ("--name", "--bank", "--b", "--out"):
        f.add_argument(x, required=True)
    f.add_argument("--mode", choices=MODES, required=True)
    r = sub.add_parser("run")
    for x in ("--set", "--endpoint", "--model", "--model-cutoff", "--batch", "--root"):
        r.add_argument(x, required=True)
    r.add_argument("--max-runs", type=int)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--score-only", action="store_true", help="the local batch is finished: scan and score it")
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        if a.cmd == "run":
            return _run(a)
        if Path(a.out).exists():
            raise SetError(f"{a.out} exists: a set is frozen once")
        d = freeze(a.name, a.bank, a.b, a.mode)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"set": a.out, "sha256": _sha(a.out), "n_tasks": len(d["task_ids"])}))
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
