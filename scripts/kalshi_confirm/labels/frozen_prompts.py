"""The one prompt every LLM labeller and referee gets, and the parser for its reply.

The prompt is the registered rubric word for word (``rubric.txt``), a short note that turns one reply object into a
list (calls are grouped by target), and text only: titles, rules, event titles, other titles in each event and the
listing date. Nothing else from the sample file is rendered.
"""

from __future__ import annotations

import json
import os
import re

# Copied from scripts/label_bakeoff/prompts.py (label-bakeoff, the frozen labels-v1 prompt). Only this block differs.
LABELS = ("EQUIVALENT", "BOUND", "CLUE", "UNRELATED")
RUBRIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rubric.txt")

GROUPING = ("You are given one TARGET market and {n} CANDIDATE markets. Apply the instructions above to each candidate "
            "separately, judging it against the TARGET. Do not use any tools. Instead of a single object, reply with one "
            'JSON object and nothing else: {{"labels": [{{"candidate": 1, "label": ..., "confidence": 0-1, '
            '"reason": "<one sentence>"}}, ...]}} with exactly one entry for each candidate number.')


def rubric() -> str:
    with open(RUBRIC, encoding="utf-8") as f:
        return f.read().strip()


def _block(head: str, x: dict, event_ref: str | None) -> str:
    lines = [head, f"Title: {x['title']}", f"Open date: {x['open_date']}"]
    if event_ref:
        lines.append(f"Event: {event_ref}")
    else:
        lines.append(f"Event title: {x['event_title'] or '(none)'}")
        if x["event_others"]:
            lines.append("Other markets in this event:")
            lines += [f"- {t}" for t in x["event_others"]]
        else:
            lines.append("Other markets in this event: (none listed)")
    lines += ["Rules/description:", x["rules"] + (" [truncated]" if x.get("rules_truncated") else "")]
    return "\n".join(lines)


def build_prompt(target: dict, pairs: list) -> str:
    """``target`` and ``pairs`` are sample records; pairs are rendered in ``pos`` order."""
    pairs = sorted(pairs, key=lambda p: p["pos"])
    if [p["pos"] for p in pairs] != list(range(1, len(pairs) + 1)):
        raise ValueError("candidate positions must be 1..n")
    parts = [rubric(), GROUPING.format(n=len(pairs)), _block("TARGET", target["text"], None)]
    shown = {target["text"]["event_title"]: "TARGET"} if target["text"]["event_title"] else {}
    for p in pairs:
        x = p["text"]
        ref = None
        if p["same_event"]:
            ref = "the same event as the TARGET"
        elif x["event_title"] in shown:
            ref = f"the same event as {shown[x['event_title']]}"
        elif x["event_title"]:
            shown[x["event_title"]] = f"CANDIDATE {p['pos']}"
        parts.append(_block(f"CANDIDATE {p['pos']}", x, ref))
    return "\n\n".join(parts) + "\n"


BATCH_GROUPING = ("You are given {t} TARGET markets, each followed by its own CANDIDATE markets; every candidate has a "
                  "pair_id. Apply the instructions above to each pair separately, judging a candidate only against the "
                  "TARGET it is listed under. Do not use any tools. Instead of a single object, reply with one JSON "
                  "object and nothing else: {example} with exactly one entry for each of the {n} pair_ids.")
BATCH_EXAMPLE = ('{{"labels": [{{"pair_id": "...", "label": ..., "confidence": 0-1{reason}}}, ...]}}')
NO_REASON = " Leave out the \"reason\" field."


def build_batch_prompt(targets: list, pairs_by_target: dict, reasons: bool = True) -> str:
    """Many targets in one call; entries are keyed by pair_id. Same rubric and same text as ``build_prompt``."""
    n = sum(len(pairs_by_target[t["key"]]) for t in targets)
    example = BATCH_EXAMPLE.format(reason=', "reason": "<one sentence>"' if reasons else "")
    note = BATCH_GROUPING.format(t=len(targets), n=n, example=example) + ("" if reasons else NO_REASON)
    return _groups([rubric(), note], targets, pairs_by_target)


COMPACT_EXAMPLE = '{"labels": [{"pair_id": "...", "label": ...}, {"pair_id": "...", "label": "CLUE", "strength": 0-1}, ...]}'
COMPACT_NOTE = (' Give "strength" only when the label is CLUE: a number from 0 to 1 for how informative the candidate is '
                'about the target (1 = strongly informative, 0 = barely). Leave out the "confidence" and "reason" '
                'fields.')


def build_compact_prompt(targets: list, pairs_by_target: dict) -> str:
    """Production format: a label per pair and a strength for clues. Same rubric and text layout as the batches."""
    n = sum(len(pairs_by_target[t["key"]]) for t in targets)
    note = BATCH_GROUPING.format(t=len(targets), n=n, example=COMPACT_EXAMPLE) + COMPACT_NOTE
    return _groups([rubric(), note], targets, pairs_by_target)


def _groups(parts: list, targets: list, pairs_by_target: dict) -> str:
    for i, t in enumerate(targets, start=1):
        parts.append(f"========== GROUP {i} ==========")
        parts.append(_block("TARGET", t["text"], None))
        shown = {t["text"]["event_title"]: "this group's TARGET"} if t["text"]["event_title"] else {}
        for p in sorted(pairs_by_target[t["key"]], key=lambda p: p["pos"]):
            x, ref = p["text"], None
            if p["same_event"]:
                ref = "the same event as this group's TARGET"
            elif x["event_title"] in shown:
                ref = f"the same event as {shown[x['event_title']]}"
            elif x["event_title"]:
                shown[x["event_title"]] = f"CANDIDATE pair_id {p['pair_id']}"
            parts.append(_block(f"CANDIDATE pair_id {p['pair_id']}", x, ref))
    return "\n\n".join(parts) + "\n"


def parse_batch(text: str, ids: list, reasons: bool = True) -> tuple[dict, str]:
    """({pair_id: {label, confidence, reason}}, problem) for a batched reply; only well-formed entries are kept."""
    s = re.sub(r"```(?:json)?", "", text or "")
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return {}, "no JSON object"
    try:
        d = json.loads(s[i:j + 1])
    except ValueError as e:
        return {}, f"bad JSON: {e}"[:200]
    entries = d.get("labels") if isinstance(d, dict) else None
    if not isinstance(entries, list):
        return {}, "no 'labels' list"
    want, out, seen, bad = set(ids), {}, set(), 0
    for e in entries:
        try:
            k = str(e["pair_id"]).strip()
            lab = str(e["label"]).strip().upper()
            conf = float(e["confidence"])
            if k not in want or lab not in LABELS or not 0 <= conf <= 1:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            bad += 1
            continue
        if k in seen:
            bad += 1
            out.pop(k, None)
            continue
        seen.add(k)
        out[k] = {"label": lab, "confidence": conf, "reason": str(e.get("reason", ""))[:600] if reasons else ""}
    problem = []
    if bad:
        problem.append(f"{bad} bad or duplicate entries")
    if len(out) != len(want):
        problem.append(f"{len(want) - len(out)} pairs missing or invalid")
    return out, "; ".join(problem)


def close_brackets(s: str) -> str:
    """``s`` with the closers a truncated JSON object is missing appended (brackets inside strings ignored)."""
    stack, quoted, escaped = [], False, False
    for ch in s:
        if quoted:
            quoted, escaped = escaped or ch != '"', not escaped and ch == "\\"
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return s.rstrip() + ('"' if quoted else "") + "".join(reversed(stack))


def parse_reply(text: str, n: int, repair: bool = False) -> tuple[dict, str]:
    """({candidate number: {label, confidence, reason}}, problem). Only well-formed entries are returned;
    ``problem`` is empty when all ``n`` candidates have exactly one well-formed entry."""
    s = re.sub(r"```(?:json)?", "", text or "")
    if repair and s.find("{") >= 0:  # sensitivity analysis only: never used by the runners
        s = close_brackets(s[s.find("{"):])
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return {}, "no JSON object"
    try:
        d = json.loads(s[i:j + 1])
    except ValueError as e:
        return {}, f"bad JSON: {e}"[:200]
    entries = d.get("labels") if isinstance(d, dict) else None
    if not isinstance(entries, list):
        return {}, "no 'labels' list"
    out, bad, seen = {}, [], set()
    for e in entries:
        try:
            k = int(e["candidate"])
            lab = str(e["label"]).strip().upper()
            conf = float(e["confidence"])
            if not 1 <= k <= n or lab not in LABELS or not 0 <= conf <= 1:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            bad.append("bad entry")
            continue
        if k in seen:
            bad.append(f"duplicate candidate {k}")
            out.pop(k, None)
            continue
        seen.add(k)
        out[k] = {"label": lab, "confidence": conf, "reason": str(e.get("reason", ""))[:600]}
    if len(out) != n:
        bad.append(f"{n - len(out)} candidates missing or invalid")
    return out, "; ".join(bad)


def parse_compact(text: str, ids: list) -> tuple[dict, dict]:
    """({pair_id: {label, strength}}, counts) for a compact reply. A CLUE needs a strength in [0, 1]; other labels get
    none. Counts: wanted pairs missing, repeated (dropped) or malformed, entries with unknown ids, unparsable reply."""
    counts = {"missing": len(ids), "duplicated": 0, "invalid": 0, "unknown": 0, "unparsable": True}
    s = re.sub(r"```(?:json)?", "", text or "")
    i, j = s.find("{"), s.rfind("}")
    try:
        entries = json.loads(s[i:j + 1])["labels"] if 0 <= i < j else None
    except (ValueError, KeyError, TypeError):
        entries = None
    if not isinstance(entries, list):
        return {}, counts
    want, seen, out = set(ids), {}, {}
    for e in entries:
        k = str(e.get("pair_id", "")).strip() if isinstance(e, dict) else ""
        if k not in want:
            counts["unknown"] += 1
            continue
        seen[k] = seen.get(k, 0) + 1
        try:
            lab = str(e["label"]).strip().upper()
            strength = float(e["strength"]) if lab == "CLUE" else None
            if lab not in LABELS or (strength is not None and not 0 <= strength <= 1):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            continue
        out[k] = {"label": lab, "strength": strength}
    for k, n in seen.items():
        if n > 1:
            out.pop(k, None)
    counts.update(unparsable=False, missing=sum(k not in seen for k in want),
                  duplicated=sum(n > 1 for n in seen.values()),
                  invalid=sum(n == 1 and k not in out for k, n in seen.items()))
    return out, counts
