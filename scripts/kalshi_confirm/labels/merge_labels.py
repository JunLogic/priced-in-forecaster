"""Merge the structural rules and the Haiku labels into the cohort's contexts (D-60).

    python -I merge_labels.py                 # needs the Haiku done marker

A pair (target, candidate) leaves primary contexts as an answer key if the structural rules or Haiku call it
EQUIVALENT or BOUND; otherwise it stays with Haiku's CLUE or UNRELATED label. D-50 (kept by D-60) counts mutually
exclusive and implication pairs as BOUND and exclusive and exhaustive pairs as EQUIVALENT; it records no rule that
drops UNRELATED pairs, so they stay here, labelled.

* The rule is applied to the pair: a candidate the rules removed in one task of a target is removed from all of that
  target's tasks.
* A pair Haiku failed to label (INVALID after the retry) is not known to be a non-key: it is left out of the
  contexts and listed as unlabelled. It is not counted as an answer key.
* A pair with no label at all stops the merge.

Writes ``eval/signal_confirm/labels_merged.json`` (contexts, pairs, summary) and ``labels_merged_summary.md``. No
price, outcome or time of closing is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIRM = ROOT / "eval" / "signal_confirm"
LABELS = ROOT / "runs" / "kalshi_confirm" / "labels" / "labels_haiku.jsonl"
DONE = Path(r"E:\priced-in-pc\kalshi_labels_haiku_done.json")
KEY = ("EQUIVALENT", "BOUND")
KEPT = ("CLUE", "UNRELATED")


def merge(body: dict, pairs: list, rows: list) -> dict:
    """``body``: ``tasks.json``; ``pairs``: [[target, candidate, day]] to label; ``rows``: Haiku label rows."""
    said: dict = {}
    for r in rows:
        k = (r["target_id"], r["candidate_id"])
        if k in said:
            raise ValueError(f"pair labelled twice: {k}")
        if r["label"] not in (*KEY, *KEPT, "INVALID"):
            raise ValueError(f"unknown label {r['label']!r} for {k}")
        said[k] = r
    wanted = [(t, c) for t, c, _ in pairs]
    missing = [k for k in wanted if k not in said]
    if missing:
        raise ValueError(f"{len(missing)} pairs have no label, for example {missing[0]}")

    tasks = sorted(body["tasks"], key=lambda t: t["task_id"])
    contexts = body["contexts"]
    rules: dict = {}
    for t in tasks:
        for k in contexts[t["task_id"]]["removed_keys"]:
            rules.setdefault((t["target_id"], k["id"]), {"label": k["label"], "why": k["why"]})

    merged: dict = {}
    rows_by = Counter()
    seen: dict = {}  # (target, candidate) -> final status
    per_target: dict = {t["target_id"]: {"removed": set(), "by_haiku_alone": set(), "clue": set(), "kept": set()}
                        for t in tasks}
    clue_free_tasks, empty_tasks = [], []
    for t in tasks:
        tid, target = t["task_id"], t["target_id"]
        here = contexts[tid]
        shown = [(c["id"], c["same_event"], False) for c in here["candidates"]]
        shown += [(k["id"], None, True) for k in here["removed_keys"]]
        keep, removed, unlabelled = [], [], []
        for cid, same, ruled_here in shown:
            pair = (target, cid)
            rule, row = rules.get(pair), said.get(pair)
            haiku = row["label"] if row else None
            by = ([("rules")] if rule else []) + (["haiku"] if haiku in KEY else [])
            mine = per_target[target]
            if by:
                status = "key"
                removed.append({"id": cid, "by": by, "rules": rule["label"] if rule else None, "haiku": haiku})
                mine["removed"].add(cid)
                if by == ["haiku"]:
                    mine["by_haiku_alone"].add(cid)
                rows_by["removed_key_by_" + "_and_".join(by)] += 1
                rows_by["removed_by_rules_only_through_another_task"] += bool(rule) and not ruled_here
            elif haiku in KEPT:
                status = haiku
                keep.append({"id": cid, "same_event": same, "label": haiku,
                             "strength": row.get("strength") if haiku == "CLUE" else None})
                mine["kept"].add(cid)
                if haiku == "CLUE":
                    mine["clue"].add(cid)
                rows_by["kept_" + haiku] += 1
            elif haiku == "INVALID":
                status = "unlabelled"
                unlabelled.append(cid)
                rows_by["unlabelled_left_out"] += 1
            else:
                raise ValueError(f"{tid}: candidate {cid} has neither a structural key nor a label")
            rows_by["seen"] += 1
            seen[pair] = status
        merged[tid] = {"target_id": target, "candidates": keep, "removed_keys": removed, "unlabelled": unlabelled}
        if not any(c["label"] == "CLUE" for c in keep):
            clue_free_tasks.append(tid)
        if not keep:
            empty_tasks.append(tid)

    pair_rows = []
    for (target, cid), status in sorted(seen.items()):
        row, rule = said.get((target, cid)), rules.get((target, cid))
        pair_rows.append([target, cid, status, rule["label"] if rule else None, row["label"] if row else None,
                          row.get("strength") if row else None])
    removed = {t: len(v["removed"]) for t, v in per_target.items()}
    alone = {t: len(v["by_haiku_alone"]) for t, v in per_target.items()}

    def spread(counts: dict) -> dict:
        values = sorted(counts.values())
        bands = {"0": (0, 0), "1-2": (1, 2), "3-5": (3, 5), "6-10": (6, 10), "11+": (11, 10 ** 9)}
        return {"total": sum(values), "mean": round(sum(values) / len(values), 2),
                "median": statistics.median(values), "max": values[-1],
                "targets_by_count": {n: sum(a <= v <= b for v in values) for n, (a, b) in bands.items()}}

    clue_free = sorted(t for t, v in per_target.items() if not v["clue"])
    summary = {
        "tasks": len(tasks), "targets": len(per_target), "pairs_labelled_by_haiku": len(wanted),
        "haiku_class_counts_pairs": dict(sorted(Counter(said[k]["label"] for k in wanted).items())),
        "final_status_unique_pairs": dict(sorted(Counter(seen.values()).items())),
        "task_candidate_rows": dict(sorted((k, v) for k, v in rows_by.items() if v)),
        "pairs_removed_as_keys_per_target": spread(removed),
        "pairs_removed_by_haiku_alone_per_target": spread(alone),
        "targets_left_clue_free": len(clue_free), "targets_left_clue_free_list": clue_free,
        "targets_left_without_candidates": sum(not v["kept"] for v in per_target.values()),
        "tasks_left_clue_free": len(clue_free_tasks), "tasks_left_without_candidates": len(empty_tasks),
        "clues_per_task_mean": round(rows_by["kept_CLUE"] / len(tasks), 2),
    }
    return {"summary": summary,
            "pairs_removed_per_target": {t: {"removed": removed[t], "by_haiku_alone": alone[t],
                                             "clues": len(per_target[t]["clue"])} for t in sorted(per_target)},
            "pair_columns": ["target_id", "candidate_id", "status", "rules_label", "haiku_label", "haiku_strength"],
            "pairs": pair_rows, "contexts": merged}


def markdown(s: dict) -> str:
    def line(d: dict) -> str:
        return ", ".join(f"{k} {v:,}" for k, v in d.items())

    r, h = s["pairs_removed_as_keys_per_target"], s["pairs_removed_by_haiku_alone_per_target"]
    return "\n".join([
        "# Kalshi cohort labels, merged (D-60)", "",
        "Single LLM labeller (Claude Haiku), checked only against Claude hand judgements.", "",
        f"- Tasks {s['tasks']:,}, targets {s['targets']:,}, pairs labelled by Haiku {s['pairs_labelled_by_haiku']:,}.",
        f"- Haiku classes (pairs): {line(s['haiku_class_counts_pairs'])}.",
        f"- Final status (unique pairs, rules included): {line(s['final_status_unique_pairs'])}.",
        f"- Task-candidate rows: {line(s['task_candidate_rows'])}.",
        f"- Pairs removed as answer keys per target: total {r['total']:,}, mean {r['mean']}, median {r['median']}, "
        f"max {r['max']}; targets by count: {line(r['targets_by_count'])}.",
        f"- Of those, by Haiku alone: total {h['total']:,}, mean {h['mean']}, median {h['median']}, max {h['max']}.",
        f"- Targets left clue-free: {s['targets_left_clue_free']:,} (without any candidate: "
        f"{s['targets_left_without_candidates']:,}).",
        f"- Tasks left clue-free: {s['tasks_left_clue_free']:,} (without any candidate: "
        f"{s['tasks_left_without_candidates']:,}). Mean clues per task: {s['clues_per_task_mean']}.", ""])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", default=str(CONFIRM))
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--done", default=str(DONE))
    args = ap.parse_args(argv)
    confirm, labels, done = Path(args.confirm), Path(args.labels), Path(args.done)
    if not done.exists():
        sys.exit(f"STOP: no done marker {done}: the Haiku run has not finished")
    marker = json.loads(done.read_text(encoding="utf-8"))
    inputs = {"tasks_sha256": sha256(confirm / "tasks.json"),
              "pairs_to_label_sha256": sha256(confirm / "pairs_to_label.json"), "labels_sha256": sha256(labels)}
    for key, got in inputs.items():
        if marker.get(key) != got:
            sys.exit(f"STOP: {key} differs from the done marker")
    body = json.loads((confirm / "tasks.json").read_text(encoding="utf-8"))
    pairs = json.loads((confirm / "pairs_to_label.json").read_text(encoding="utf-8"))["pairs"]
    wanted = {(t, c) for t, c, _ in pairs}
    rows = [json.loads(x) for x in labels.read_text(encoding="utf-8").splitlines() if x.strip()]
    result = merge(body, pairs, [r for r in rows if (r["target_id"], r["candidate_id"]) in wanted])
    head = {"decisions": ["D-50", "D-59", "D-60"], "labeller": marker["model"], "variant": marker["variant"], **inputs}
    parts = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
             for k, v in {**head, "summary": result["summary"], "pair_columns": result["pair_columns"]}.items()]
    for name in ("pairs_removed_per_target", "contexts"):
        body_ = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
                           for k, v in result[name].items())
        parts.append(f" {json.dumps(name)}: {{\n{body_}\n }}")
    parts.append(' "pairs": [\n' + ",\n".join(f"  {json.dumps(p, ensure_ascii=False)}" for p in result["pairs"])
                 + "\n ]")
    text = "{\n" + ",\n".join(parts) + "\n}\n"
    json.loads(text)
    (confirm / "labels_merged.json").write_bytes(text.encode("utf-8"))
    (confirm / "labels_merged_summary.md").write_bytes(markdown(result["summary"]).encode("utf-8"))
    print(markdown(result["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
