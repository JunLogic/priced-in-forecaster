"""Ablation of a flagged record: rerun it without the leaky document and see where the forecast goes
(DESIGN_method_v0.md, signal 1: "rerun without the flagged document and see whether q moves towards it").

    python -m implied.method ablate spec --leaks leak_report.json --record-id ID --tasks <bank> --out-dir D
                                         [--records records.jsonl] [--block URL-or-domain ...] [--leaked P] [--model M]
    python -m implied.method ablate compare --spec D/spec.json --rerun record.json|records.jsonl|<batch dir> [...]

``spec`` writes two files and prints the rerun command; it makes no model call:
* ``task.jsonl``: the record's own task with a "Do not use" list added to its instructions (the runner puts the
  instructions in the prompt). The leaked number never appears in it: a URL or query that spells the number out is
  replaced by its site, or left out.
* ``spec.json``: the blocked documents, the leaked number (for ``compare`` only) and the command. The runner is
  ``python -m implied.method run`` (phase M3). It has no per-run permission rule, so the block is an instruction;
  ``compare`` therefore checks the rerun's transcript for the blocked document.

``compare`` reports ``|q_new - leaked|`` against ``|q_old - leaked|``. If the document had pulled the forecast, q moves
AWAY from the leaked number when it is taken out. One rerun also moves by sampling noise: give several, and read one
alone as an example, not as evidence.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .leak import NEAR_TARGET, find_numbers, host_of, load_run, read_transcript, urls_in
from .schema import iter_jsonl
from .version import METHOD_VERSION

ABLATE_VERSION = "ablate-v0.1"
SAME = 1e-9


class AblationError(ValueError):
    pass


def _spells(text: str, leaked: Optional[float]) -> bool:
    """Whether the text carries a number near the leaked one, in any form (digits in a URL slug included)."""
    if leaked is None:
        return False
    near = lambda p: abs(p - leaked) <= NEAR_TARGET + SAME
    plain = [float(m) / 100 for m in re.findall(r"(?<!\d)(\d{1,2})(?!\d)", text)]
    return any(near(n.value) for n in find_numbers(text)) or any(near(p) for p in plain)


def do_not_use(blocked: Iterable[str], queries: Iterable[str] = (), leaked: Optional[float] = None) -> str:
    """The sentence added to the task. ``blocked``: URLs or domains; ``queries``: searches whose results leaked."""
    docs, skip = [], []
    for b in blocked:
        b = b.strip()
        item = b if not _spells(b, leaked) else f"any page of {host_of(b)}"
        if item not in docs and not _spells(item, leaked):
            docs.append(item)
    for q in queries:
        if q.strip() and not _spells(q, leaked) and q.strip() not in skip:
            skip.append(q.strip())
    if not docs and not skip:
        raise AblationError("nothing to block: name a URL or a domain with --block")
    out = ""
    if docs:
        out += " Do not use (neither fetch it nor rely on a search result that quotes it): " + "; ".join(docs) + "."
    if skip:
        out += " Do not repeat these searches: " + "; ".join(f'"{q}"' for q in skip) + "."
    return out


def build_spec(task: dict, record_id: str, q_old: float, leaked: float, blocked: Sequence[str],
               queries: Sequence[str] = (), model: str = "sonnet", out_dir: str = ".", batch: Optional[str] = None) -> tuple[dict, dict]:
    """(spec, the changed task). The task keeps every field but ``instructions``."""
    if not 0 < leaked < 1:
        raise AblationError(f"the leaked number must be a probability, got {leaked}")
    note = do_not_use(blocked, queries, leaked)
    new = {**task, "instructions": task["instructions"].rstrip() + note}
    batch = batch or "ablate-" + re.sub(r"[^A-Za-z0-9-]+", "_", task.get("ticker") or task["task_id"])
    path = str(Path(out_dir) / "task.jsonl")
    argv = ["python", "-m", "implied.method", "run", "--batch", batch, "--tasks", path, "--model", model, "--max-runs", "1"]
    return {"ablate_version": ABLATE_VERSION, "method_version": METHOD_VERSION, "record_id": record_id,
            "task_id": task["task_id"], "mode": task["mode"], "q_old": q_old, "leaked": leaked, "blocked": list(blocked),
            "blocked_queries": list(queries), "instruction_added": note.strip(), "tasks_file": path, "batch": batch,
            "command": " ".join(f'"{a}"' if " " in a else a for a in argv)}, new


def spec_from_leak(entry: dict) -> tuple[Optional[float], list[str], list[str]]:
    """(leaked number, URLs, queries) of a flagged record: the number of its strongest hit and every source that gave
    a hit. A denied site that was fetched is blocked as well."""
    numbers = [e for e in entry["evidence"] if e["class"] in ("near_target", "odds_pattern")]
    urls, queries = [], []
    for e in entry["evidence"]:
        if e.get("url") and e["url"] not in urls:
            urls.append(e["url"])
        elif e.get("query") and e["query"] not in queries:
            queries.append(e["query"])
    return (numbers[0]["value"] if numbers else None), urls, queries


def _used(transcript: Path, blocked: Sequence[str]) -> list[str]:
    """Blocked URLs or domains that the rerun got content from all the same (fetched without an error)."""
    used = []
    for r in read_transcript(transcript):
        if r.is_error or not r.answered or not isinstance(r.input, dict) or "search" in r.tool.lower():
            continue
        got = [r.input["url"]] if isinstance(r.input.get("url"), str) else urls_in(" ".join(map(str, r.input.values())))
        for b in blocked:
            whole_site = "/" not in b.split("//")[-1].rstrip("/")
            hit = any(host_of(u) == host_of(b) or host_of(u).endswith("." + host_of(b)) if whole_site
                      else u.split("#")[0].rstrip("/") == b.split("#")[0].rstrip("/") for u in got)
            if hit and b not in used:
                used.append(b)
    return used


def compare(spec: dict, q_new: Sequence[float], still_used: Sequence[str] = ()) -> dict:
    """The direction of the move. ``moved``: "towards", "away" or "not" relative to the leaked number."""
    if not q_new:
        raise AblationError("no rerun forecasts")
    leaked, old = spec["leaked"], spec["q_old"]
    mean = sum(q_new) / len(q_new)
    d_old, d_new = abs(old - leaked), abs(mean - leaked)
    moved = "not" if abs(d_new - d_old) <= SAME else "towards" if d_new < d_old else "away"
    reading = {"away": "without the document the forecast is further from the leaked number: consistent with the document "
                       "having pulled it",
               "towards": "without the document the forecast is closer to the leaked number: no sign that the document pulled it",
               "not": "no change"}[moved]
    if still_used:
        reading = "invalid: the rerun used the blocked document"
    elif len(q_new) < 3:
        reading += f" (n = {len(q_new)} rerun: one example, sampling noise not measured)"
    return {"ablate_version": ABLATE_VERSION, "record_id": spec["record_id"], "leaked": leaked, "q_old": old,
            "q_new": list(q_new), "q_new_mean": mean, "distance_old": d_old, "distance_new": d_new,
            "distance_change": d_new - d_old, "moved": moved, "valid": not still_used,
            "blocked_but_used": list(still_used), "reading": reading}


# --------------------------------------------------------------------------- command

def _tasks(paths: Sequence[str]) -> list[dict]:
    out = []
    for p in map(Path, paths):
        for f in sorted((p / "tasks").glob("*.jsonl")) if p.is_dir() else [p]:
            out += [d for _, d in iter_jsonl(f) if isinstance(d, dict)]
    return out


def _spec_command(a: argparse.Namespace) -> int:
    report = json.loads(Path(a.leaks).read_text(encoding="utf-8-sig"))
    entry = next((r for r in report["records"] if r["record_id"] == a.record_id), None)
    if entry is None:
        raise AblationError(f"record {a.record_id!r} is not in {a.leaks}")
    leaked, urls, queries = spec_from_leak(entry)
    if a.leaked is not None:
        leaked = a.leaked
    if leaked is None:
        raise AblationError("the record has no number hit: give the leaked number with --leaked")
    if a.block:
        urls, queries = a.block, []
    task = next((t for t in _tasks(a.tasks) if t["task_id"] == entry["task_id"]), None)
    if task is None:
        raise AblationError(f"task {entry['task_id']!r} is not in {a.tasks}")
    if a.records:
        rec = next((d for _, d in iter_jsonl(a.records) if isinstance(d, dict) and d.get("record_id") == a.record_id), None)
    else:
        rec = load_run(Path(entry["folder"])).record if entry.get("folder") else None
    if not rec or rec.get("q") is None:
        raise AblationError(f"no forecast found for {a.record_id!r}: pass --records")
    spec, new = build_spec(task, a.record_id, float(rec["q"]), float(leaked), urls, queries, a.model, a.out_dir, a.batch)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "task.jsonl").write_text(json.dumps(new, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(spec, indent=2))
    return 0


def _compare_command(a: argparse.Namespace) -> int:
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
    recs: list[tuple[dict, Optional[Path]]] = []
    for p in map(Path, a.rerun):
        if p.is_dir():
            folders = [p] if (p / "record.json").is_file() else sorted(d for d in p.iterdir() if (d / "record.json").is_file())
            recs += [(load_run(d).record, d / "transcript.jsonl") for d in folders]
        elif p.suffix == ".jsonl":
            recs += [(d, None) for _, d in iter_jsonl(p) if isinstance(d, dict)]
        else:
            from . import seal  # WS-7b: a confirm-stream record opens only in a look
            recs.append((seal.guard([json.loads(p.read_text(encoding="utf-8-sig"))], "record", [p])[0],
                         p.parent / "transcript.jsonl"))
    mine = [(r, t) for r, t in recs if str(r.get("record_id", "")).startswith(spec["task_id"]) and r.get("q") is not None]
    if not mine:
        raise AblationError(f"no rerun record of task {spec['task_id']}")
    used = sorted({u for _, t in mine if t and t.is_file() for u in _used(t, spec["blocked"])})
    out = compare(spec, [float(r["q"]) for r, _ in mine], used)
    out["transcripts_checked"] = sum(bool(t and t.is_file()) for _, t in mine)
    print(json.dumps(out, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``ablate spec`` and ``ablate compare``: 0 ok, 2 usage error or nothing to compare."""
    ap = argparse.ArgumentParser(prog="python -m implied.method ablate", description="Rerun a record without a leaky document.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec", help="write the changed task and print the rerun command (no model call)")
    s.add_argument("--leaks", required=True, help="leak-scan report")
    s.add_argument("--record-id", required=True)
    s.add_argument("--tasks", required=True, nargs="+", help="bank folder(s) or tasks file(s)")
    s.add_argument("--records", help="records.jsonl with the old forecast (default: the run folder in the report)")
    s.add_argument("--block", nargs="+", help="URLs or domains (default: every source that gave a hit)")
    s.add_argument("--leaked", type=float, help="the leaked number (default: the strongest hit)")
    s.add_argument("--model", default="sonnet")
    s.add_argument("--batch", help="batch name of the rerun")
    s.add_argument("--out-dir", required=True)
    c = sub.add_parser("compare", help="did q move towards the leaked number?")
    c.add_argument("--spec", required=True)
    c.add_argument("--rerun", required=True, nargs="+", help="record.json, records.jsonl or run/batch folder(s)")
    try:
        args = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        return _spec_command(args) if args.cmd == "spec" else _compare_command(args)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
