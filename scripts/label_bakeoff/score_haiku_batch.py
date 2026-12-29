"""Score the Haiku batch grid against the FINAL truth. Meant to be started with
``E:\\priced-in-pc\\haiku_batch_score.ps1``.

    python scripts/label_bakeoff/score_haiku_batch.py

Prints three tables (one row per variant, the unbatched run first) and writes ``eval/label_bakeoff/haiku_grid.json``.
No model is called and no database is opened.

Keys caught = true answer keys labelled EQUIVALENT or BOUND. Keys leaked = labelled CLUE or UNRELATED. A key with a
missing or invalid label is neither. Tokens per pair, summing every attempt: *overhead* = the CLI's own tokens plus the
rubric and instructions repeated in each call (estimated from characters); *content* = the rest of the input plus the
visible reply; *thinking* = reported thinking tokens. The projection assumes the same pairs per call as the test.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_haiku_batch as grid  # noqa: E402
from bake_common import ANSWER_KEY, OUT, RUN, SAMPLE, read_json, read_jsonl, write_json  # noqa: E402
from final_analysis import method_metrics, union  # noqa: E402
from metrics import accepted, class2, final_truth, pc, read_adjudication, table, truth_rows  # noqa: E402
from prompts import GROUPING, rubric  # noqa: E402

CLI_OVERHEAD = 681  # input tokens the CLI adds to each Haiku call (measured in the first smoke test)
BATCH_PRICE = {False: (0.05, 0.25), True: (0.25, 1.25)}  # USD / MTok in, out; True = prompt over 100,000 tokens
LONG_PROMPT = 100_000
UNIVERSE = 47_522  # unique train pairs not already labelled by the rules
BASE = "unbatched"


def baseline_records(run_dir: str, sample: dict) -> list:
    """The unbatched calls in the grid's record shape."""
    pairs: dict = {}
    for p in sample["pairs"]:
        pairs.setdefault(p["target"], []).append(p["pair_id"])
    head = len(rubric()) + len(GROUPING.format(n=4)) + 4
    out = []
    for n, r in enumerate(read_jsonl(os.path.join(run_dir, "calls_haiku.jsonl"))):
        if r["status"] in ("ok", "malformed"):
            ids = pairs[r["target"]]
            bad = 0 if r["status"] == "ok" else len(ids) - len(r.get("labels") or {})
            out.append({**r, "batch": r["target"], "pair_ids": ids, "head_chars": head,
                        "counts": {"missing": bad, "duplicated": 0, "invalid": 0}})
    return out


def usage_of(records: list) -> dict:
    """Tokens and seconds per pair over every answered attempt (retries paid), and the projection to ``UNIVERSE``."""
    calls = [r for r in records if r["status"] in ("ok", "malformed") and r.get("tokens")]
    if not calls:
        return {}
    first = {}
    for r in calls:
        first.setdefault(r["batch"], r)
    pairs = sum(len(r["pair_ids"]) for r in first.values())
    tok = [grid.totals(r) for r in calls]
    fixed = [min(CLI_OVERHEAD + r["head_chars"] * grid.TOKENS_PER_CHAR, t["input"]) for r, t in zip(calls, tok)]
    inp, out, think = (sum(t[k] for t in tok) for k in ("input", "output", "thinking"))
    per = {"overhead": sum(fixed) / pairs, "content": (inp - sum(fixed) + out - think) / pairs,
           "thinking": think / pairs, "input": inp / pairs, "cached": sum(t["cached"] for t in tok) / pairs,
           "output": out / pairs}
    per["total"] = per["overhead"] + per["content"] + per["thinking"]
    seconds = sum(r.get("wall_s", 0) for r in records if r["status"] in ("ok", "malformed")) / pairs
    n_calls = math.ceil(UNIVERSE / (pairs / len(first))) * len(calls) / len(first)
    usd = 0.0
    for t in tok:
        api_in = max(t["input"] - CLI_OVERHEAD, 0)
        price_in, price_out = BATCH_PRICE[api_in > LONG_PROMPT]
        usd += (api_in * price_in + t["output"] * price_out) / 1e6
    return {"attempts": len(calls), "calls": len(first), "pairs": pairs, "per_pair": per, "seconds_per_pair": seconds,
            "max_input": max(t["input"] for t in tok), "max_output": max(t["output"] for t in tok),
            "cut_off": sum(grid.cut_off(r) for r in calls),
            "projection": {"pairs": UNIVERSE, "calls": round(n_calls), "hours": seconds * UNIVERSE / 3600,
                           "tokens": per["total"] * UNIVERSE, "thinking_tokens": per["thinking"] * UNIVERSE,
                           "batch_api_usd": usd / pairs * UNIVERSE}}


def first_attempt(records: list) -> dict:
    """Missing, duplicated and invalid pairs on the first answered attempt of each call."""
    first = {}
    for r in records:
        if r["status"] in ("ok", "malformed"):
            first.setdefault(r["batch"], r)
    return {k: sum(r["counts"][k] for r in first.values()) for k in ("missing", "duplicated", "invalid")}


def quality(said: dict, rows: list, base: dict, rules: dict, terra10: dict) -> dict:
    """Metrics over the pairs ``said`` covers."""
    mine = [r for r in rows if r["pair_id"] in said]
    ids = [r["pair_id"] for r in mine]
    m = method_metrics(mine, said)
    out = {"pairs": len(ids), "invalid": m["invalid"], "invalid_rate": m["invalid"] / len(ids),
           "keys": m["recall"]["n"], "caught": m["recall"]["k"], "leaked": m["leak2"]["k"],
           "leaked_as_clue": m["leak1"]["k"], "keys_invalid": m["invalid_keys"], "precision": m["precision"],
           "recall": m["recall"], "agree4": sum(said[i] == base[i] for i in ids),
           "agree_key": sum(class2(said[i]) == class2(base[i]) for i in ids),
           "keys_lost": sum(base[i] in ANSWER_KEY and said[i] not in ANSWER_KEY for i in ids),
           "keys_gained": sum(said[i] in ANSWER_KEY and base[i] not in ANSWER_KEY for i in ids)}
    if terra10:
        u = {i: union([rules[i], said[i], terra10[i]["label"]]) for i in ids}
        out["leaked_with_rules_and_terra10"] = method_metrics(mine, u)["leak2"]["k"]
    return out


def score(sample: dict, labels: dict, adj: list, batch: dict, run_dir: str = RUN) -> dict:
    rows = truth_rows(sample, final_truth(sample, labels, adj), accepted(adj))
    base = {p["pair_id"]: labels["haiku"][p["pair_id"]]["label"] for p in sample["pairs"]}
    rules = {p["pair_id"]: p["rules"]["label"] or "NONE" for p in sample["pairs"]}
    terra10 = batch.get("terra10", {})
    terra10 = terra10 if len(terra10) == len(sample["pairs"]) else {}
    records = baseline_records(run_dir, sample)
    res = {BASE: {"targets_per_call": 1, "effort": "medium", "status": "done",
                  "quality": quality(base, rows, base, rules, terra10), "usage": usage_of(records),
                  "first_attempt": first_attempt(records)}}
    for name, v in grid.VARIANTS.items():
        records = read_jsonl(grid.path_of(name, run_dir))
        got = grid.labels_of(name, records)
        want = [i for ids, _, _ in grid.calls_of(name, sample) for i in ids]
        entry = {"targets_per_call": v["size"], "effort": v["effort"] or "default", "single": v["single"]}
        if len(got) < len(want):
            why = "" if records else grid.gate(name, run_dir)
            entry["status"] = why or (f"incomplete: {len(got)}/{len(want)} pairs" if records else "not run")
        else:
            said = {i: got[i]["label"] for i in want}
            entry.update(status="done", quality=quality(said, rows, base, rules, terra10), usage=usage_of(records),
                         first_attempt=first_attempt(records))
            if v["single"]:  # the unbatched run on the same pairs, since this one covers only part of the sample
                entry["unbatched_same_pairs"] = quality({i: base[i] for i in want}, rows, base, rules, terra10)
        res[name] = entry
    return res


def render(res: dict) -> str:
    def title(name: str) -> str:
        return name + " (n=1)" if res[name].get("single") else name

    q_rows, t_rows, p_rows, notes = [], [], [], []
    for name, e in res.items():
        if e["status"] != "done":
            notes.append(f"- {title(name)}: {e['status']}")
            continue

        def line(label: str, q: dict, first: dict | None) -> list:
            return [label, e["targets_per_call"], e["effort"], q["pairs"],
                    "-" if first is None else f"{first['missing']} / {first['duplicated']} / {first['invalid']}",
                    f"{q['invalid']} = {pc(q['invalid_rate'])}", f"{q['caught']}/{q['keys']}",
                    f"{q['leaked']}/{q['keys']} ({q['leaked_as_clue']} as CLUE)",
                    f"{q['precision']['k']}/{q['precision']['n']} = {pc(q['precision']['rate'])}",
                    f"{q['agree4']} / {q['agree_key']} of {q['pairs']}",
                    q.get("leaked_with_rules_and_terra10", "-")]

        q_rows.append(line(title(name), e["quality"], e["first_attempt"]))
        if "unbatched_same_pairs" in e:
            row = line(f"unbatched, same pairs as {name}", e["unbatched_same_pairs"], None)
            row[1], row[2] = 1, "medium"
            q_rows.append(row)
        u = e["usage"]
        if not u:
            continue
        p, j = u["per_pair"], u["projection"]
        t_rows.append([title(name), f"{p['overhead']:,.0f}", f"{p['content']:,.0f}", f"{p['thinking']:,.0f}",
                       f"{p['total']:,.0f}", f"{p['input']:,.0f} / {p['output']:,.0f}", f"{p['cached']:,.0f}",
                       f"{u['seconds_per_pair']:.2f}", f"{u['max_input']:,} / {u['max_output']:,}", u["cut_off"],
                       f"{u['attempts']} for {u['calls']}"])
        p_rows.append([title(name), f"{j['calls']:,}", f"{j['hours']:,.1f}", f"{j['tokens'] / 1e6:,.1f} M",
                       f"{j['thinking_tokens'] / 1e6:,.1f} M", f"${j['batch_api_usd']:,.2f}"])
    out = ["### Quality against FINAL truth\n", table(
        ["variant", "targets / call", "effort", "pairs", "first attempt: missing / duplicated / invalid",
         "final invalid or missing", "answer keys caught", "keys leaked (CLUE or UNRELATED)", "precision",
         "agrees with unbatched (4-class / key)", "leaked by rules + this + Terra10"], q_rows),
        "### Tokens and time per pair (every attempt counted)\n", table(
        ["variant", "overhead", "content", "thinking", "total", "input / output", "cached input", "seconds",
         "largest call: input / output", "calls cut off", "attempts"], t_rows),
        f"### Projection to {UNIVERSE:,} pairs (same pairs per call; one call at a time)\n", table(
        ["variant", "calls", "hours", "tokens", "of which thinking", "Batch API cost (estimate)"], p_rows)]
    if notes:
        out.append("### Not scored\n\n" + "\n".join(notes) + "\n")
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sample = read_json(SAMPLE)
    labels = read_json(os.path.join(OUT, "labels.json"))
    adj, problems = read_adjudication(os.path.join(OUT, "adjudicate.csv"))
    if problems:
        sys.exit(f"adjudicate.csv has {len(problems)} rows without a valid ARJUN_LABEL")
    res = score(sample, labels, adj, read_json(os.path.join(OUT, "batch_labels.json")))
    write_json(os.path.join(OUT, "haiku_grid.json"), res)
    print(render(res))
    print(f"written: {os.path.join(OUT, 'haiku_grid.json')}")


if __name__ == "__main__":
    main()
