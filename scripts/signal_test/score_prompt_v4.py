"""Score the prompt v4 variants on the frozen prompt-dev set. EXPLORATORY: dev set only.

pv4_launch.py scripts.signal_test.score_prompt_v4 --queue    # overnight journals -> results doc, CSVs, decks
pv4_launch.py scripts.signal_test.score_prompt_v4 --smoke    # smoke journals -> runs/ (not committed)

Gains are paired KL differences (reference minus variant, so positive favours the variant) with 95% CIs from
an event-clustered bootstrap (seed 404, 10,000 resamples). Truth is read here only, from the committed
Prompt 1 re-score table (t+7 and as-of target prices).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

from implied.forecaster.gates import cluster_bootstrap
from implied.forecaster.reward import kl

from . import prompt_v4 as pv
from .baselines import ROOT, check_db

BOOT_SEED, N_BOOT = 404, 10_000
DOC = ROOT / "docs" / "build" / "PROMPT_V4_DEV_results.md"
RESULTS = pv.OUT / "prompt_v4" / "results"
DECKS = ROOT.parent / "prompt_v4_decks"
LABEL = "EXPLORATORY"
EPS = 1e-9


def ci(diff, events) -> dict:
    return cluster_bootstrap(np.asarray(diff, float), list(events), n_boot=N_BOOT, seed=BOOT_SEED)


def truth_table() -> dict:
    pv.task_folds()            # verifies the committed re-score table
    with pv.RESCORE_TASKS.open(encoding="utf-8", newline="") as src:
        rows = {r["task_id"]: r for r in csv.DictReader(src)}
    out = {}
    for tid, r in rows.items():
        try:
            asof = float(r["truth_as_of"])
        except ValueError:
            asof = float("nan")
        out[tid] = {"y": float(r["truth_t7"]), "y_asof": asof, "p_P": float(r["p_P"]), "p_P_lam": float(r["p_P→B"]),
                    "status_P": r["status_P"], "p_B": float(r["p_B"]), "p_V": float(r["p_V"])}
    return out


def lam_shrink(q: float, baseline: float, lam: float) -> float:
    return pv.confidence_shrink(q, baseline, lam, "medium")[0]


def load_runs(run_dir: Path, variants) -> dict:
    runs = {}
    for v in variants:
        recs = pv.read_records(run_dir / f"{v}.jsonl")
        by_id = {}
        for r in recs:
            if r["task_id"] in by_id:
                raise ValueError(f"duplicate {v} record for {r['task_id']}")
            by_id[r["task_id"]] = r
        runs[v] = by_id
    return runs


def arm_rows(inputs, truth, runs) -> dict:
    """Every scored arm: {name: {task_id: (q, ref_B, ref_V)}} plus run records for diagnostics."""
    arms = {}
    dev = sorted(inputs)
    arms["B"] = {t: inputs[t]["B"] for t in dev}
    arms["V"] = {t: inputs[t]["V"] for t in dev}
    arms["V0"] = {t: truth[t]["p_P"] for t in dev}
    arms["V0→λ"] = {t: truth[t]["p_P_lam"] for t in dev}
    for v, recs in runs.items():
        if not recs:
            continue
        base = {t: (inputs[t]["baseline_bound"] if v == "V6" else inputs[t]["B"]) for t in recs}
        if v in ("V5", "V6", "V7"):
            arms[v] = {t: r["q_final"] for t, r in recs.items()}
            arms[f"{v} raw"] = {t: r["q_raw"] for t, r in recs.items()}
        else:
            arms[v] = {t: r["q_raw"] for t, r in recs.items()}
            arms[f"{v}→λ"] = {t: (lam_shrink(r["q_raw"], base[t], inputs[t]["lambda"]) if r["status"] == "VALID"
                                  else r["q_raw"]) for t, r in recs.items()}
        if v == "V6":
            arms["V6 clipped"] = {t: bound_clip(inputs[t]["bounds"], r["q_final"]) for t, r in recs.items()}
            arms["B∩bound"] = {t: inputs[t]["baseline_bound"] for t in recs}
            arms["V∩bound"] = {t: inputs[t]["V_bound"] for t in recs}
        if v == "V7":
            arms["Framework"] = {t: inputs[t]["framework"]["p"] for t in recs}
    return arms


def bound_clip(bounds: dict, q: float) -> float:
    if bounds["lower"] is not None:
        q = max(q, bounds["lower"])
    if bounds["upper"] is not None:
        q = min(q, bounds["upper"])
    return q


def metrics(name, preds, inputs, truth, runs, ref_b="B", ref_v="V", arms=None) -> dict:
    ids = sorted(preds)
    events = [inputs[t]["event"] for t in ids]
    y = np.array([truth[t]["y"] for t in ids])
    q = np.array([preds[t] for t in ids])
    b = np.array([arms[ref_b][t] for t in ids])
    v = np.array([arms[ref_v][t] for t in ids])
    loss = np.array([kl(a, c) for a, c in zip(y, q)])
    loss_b = np.array([kl(a, c) for a, c in zip(y, b)])
    loss_v = np.array([kl(a, c) for a, c in zip(y, v)])
    gb, gv = ci(loss_b - loss, events), ci(loss_v - loss, events)
    moved = np.abs(q - b) > EPS
    truth_moved = np.abs(y - b) > EPS
    use = moved & truth_moved
    y_asof = np.array([truth[t]["y_asof"] for t in ids])
    as_ok = np.isfinite(y_asof) & (np.abs(y - y_asof) > EPS) & (np.abs(q - y_asof) > EPS)
    row = {
        "label": LABEL, "arm": name, "ref_B": ref_b, "ref_V": ref_v, "tasks": len(ids), "events": len(set(events)),
        "mean_kl": float(loss.mean()),
        "gain_vs_B": gb["mean"], "gain_vs_B_lo": gb["lo"], "gain_vs_B_hi": gb["hi"],
        "gain_vs_V": gv["mean"], "gain_vs_V_lo": gv["lo"], "gain_vs_V_hi": gv["hi"],
        "moved_share": float(moved.mean()),
        "direction_acc_vs_B": float((np.sign(q - b) == np.sign(y - b))[use].mean()) if use.any() else None,
        "direction_n_vs_B": int(use.sum()),
        "direction_acc_vs_asof": float((np.sign(q - y_asof) == np.sign(y - y_asof))[as_ok].mean()) if as_ok.any() else None,
        "direction_n_vs_asof": int(as_ok.sum()),
        "mean_abs_move": float(np.abs(q - b).mean()), "mean_abs_truth_move": float(np.abs(y - b).mean()),
        "mean_abs_truth_move_from_asof": float(np.nanmean(np.abs(y - y_asof))),
    }
    variant = name.split(" ")[0].split("→")[0]
    recs = runs.get(variant, {})
    if recs:
        rs = [recs[t] for t in ids if t in recs]
        words = sorted(r.get("thinking_words") or 0 for r in rs)
        row.update({
            "loop_rate": sum(r["status"] == "LOOP" for r in rs) / len(rs),
            "invalid_rate": sum(r["status"] == "INVALID" for r in rs) / len(rs),
            "error_count": sum(r["status"] == "ERROR" for r in rs),
            "loop_detector_fired_share": sum(r.get("loop_detected_at") is not None for r in rs) / len(rs),
            "thinking_words_median": float(np.median(words)), "thinking_words_p95": float(np.quantile(words, 0.95)),
            "gpu_seconds": sum(r.get("wall_seconds") or 0 for r in rs),
            "confidence_low_med_high": "/".join(str(sum(r.get("confidence") == c for r in rs)) for c in pv.CONF_MULT)
            if variant in ("V5", "V6", "V7") else "",
        })
    elif name.startswith("V0"):
        st = [truth[t]["status_P"] for t in ids]
        row.update({"loop_rate": sum(s == "length" for s in st) / len(st),
                    "invalid_rate": sum(s not in ("valid", "length") for s in st) / len(st)})
    return row


def step(later, earlier, arms, inputs, truth, subset=None, note="") -> dict:
    ids = sorted(set(arms[later]) & set(arms[earlier]) & (subset or set(arms[later])))
    events = [inputs[t]["event"] for t in ids]
    d = [kl(truth[t]["y"], arms[earlier][t]) - kl(truth[t]["y"], arms[later][t]) for t in ids]
    s = ci(d, events)
    return {"label": LABEL, "later": later, "earlier": earlier, "tasks": s["n"], "events": s["clusters"],
            "gain": s["mean"], "lo": s["lo"], "hi": s["hi"], "note": note}


def calibration(preds, truth) -> list[dict]:
    rows = []
    edges = np.linspace(0, 1, 11)
    ids = sorted(preds)
    q = np.array([preds[t] for t in ids])
    y = np.array([truth[t]["y"] for t in ids])
    for i in range(10):
        hi_inclusive = i == 9
        m = (q >= edges[i]) & ((q <= edges[i + 1]) if hi_inclusive else (q < edges[i + 1]))
        rows.append({"bin": f"{edges[i]:.1f}–{edges[i + 1]:.1f}", "n": int(m.sum()),
                     "mean_forecast": float(q[m].mean()) if m.any() else None,
                     "mean_truth": float(y[m].mean()) if m.any() else None})
    return rows


def tightness_split(arms, inputs, truth) -> list[dict]:
    if "V6" not in arms:
        return []
    ids = sorted(arms["V6"])
    tight = np.array([inputs[t]["bounds"]["tightness"] for t in ids])
    cuts = np.quantile(tight, [1 / 3, 2 / 3])
    tercile = np.where(tight <= cuts[0], 0, np.where(tight <= cuts[1], 1, 2))
    out = []
    for k, name in enumerate(("tight (closest third)", "middle third", "loose (farthest third)")):
        sel = {t for t, g in zip(ids, tercile) if g == k}
        if not sel:
            continue
        span = tight[tercile == k]
        for later, earlier in (("V6", "B∩bound"), ("V6", "V∩bound"), ("V6", "V5"), ("V6 clipped", "B∩bound")):
            if earlier in arms:
                r = step(later, earlier, arms, inputs, truth, subset=sel)
                r["tercile"] = name
                r["tightness_range"] = f"{span.min():.3f}–{span.max():.3f}"
                out.append(r)
    return out


def deck_page(variant: str) -> str:
    """The 84e10b7 trace-viewer page, relabelled for one prompt v4 variant. Fails if the template moved."""
    from . import build_trace_viewer as tv

    page = tv.PAGE
    replacements = {
        "<title>Qwen v3c reasoning traces</title>": f"<title>Prompt v4 {variant} traces ({LABEL}, dev only)</title>",
        "<h1>Qwen v3c reasoning traces</h1>": f"<h1>Prompt v4 · {variant} traces ({LABEL}, dev only)</h1>",
        "Base rate given to P": "Baseline B",
        "P · with clues": f"{variant} · final (after shrink or fallback)",
        "P0 · without clues": f"{variant} · raw model answer",
        "Exact P prompt": "Exact prompt",
        "trace_viewer_arjun.csv": f"prompt_v4_{variant}_notes.csv",
        'const arms = ["B", "V", "C", "A", "P", "P0"];': 'const arms = ["B", "V", "V0", "P0", "P"];',
        ('  Truth: "Actual price · +7d", B: "B · base rate", V: "V · v1.2 on clues", C: "C · no thinking",\n'
         '  A: "A · anchored", P: "P · thinking with clues", P0: "P0 · thinking without clues"'):
        ('  Truth: "Actual price · +7d", B: "B · baseline", V: "V · v1.2 on clues", V0: "V0 · v3c P",\n'
         f'  P0: "{variant} · raw", P: "{variant} · final"'),
    }
    for old, new in replacements.items():
        if page.count(old) != 1:
            raise ValueError(f"trace-viewer template changed: {old!r}")
        page = page.replace(old, new)
    return page


def deck_html(variant, inputs, truth, recs, arms) -> str:
    from . import build_trace_viewer as tv

    page = deck_page(variant)
    cards = []
    order = sorted(recs)
    random.Random(BOOT_SEED).shuffle(order)
    for tid in order:
        r, inp = recs[tid], inputs[tid]
        base = r["baseline"]
        if variant in ("V1", "V2"):
            clues = [{**c, "rules": "", "haiku": None, "terra": None} for c in inp["v3c_clues"]]
        else:
            clues = [{"question": c["question"], "price": c["price"],
                      "strength": c.get("relevance", c.get("strength")),
                      "rules": f"{c['relation']} · deadline {c['deadline']} ({c['days_to_deadline']} days)\n"
                               f"{c['rules_summary']}", "haiku": None, "terra": None}
                     for c in inp["payload_relevance"]["clues"]]
        preds = {"B": arms["B"][tid], "V": arms["V"][tid], "V0": arms["V0"][tid], "P0": r["q_raw"], "P": r["q_final"]}
        y = truth[tid]["y"]
        cards.append({
            "task_id": tid, "stratum": inp["stratum"], "as_of": inp["as_of"],
            "group_name": f"{r['status']}" + (f" ({r.get('stop_reason')})" if r.get("stop_reason") else ""),
            "question": inp["question"], "rules": inp["target_rules"], "base": base,
            "base_decimal": f"{base:.2f}", "base_percent": f"{base * 100:.0f}%", "clues": clues,
            "thinking": r.get("thinking") or "", "prompt": pv.build_messages(inp, variant),
            "cut_off": r["status"] == "LOOP", "p_fallback": r["status"] != "VALID",
            "p0_fallback": r["status"] != "VALID", "predictions": preds, "truth_price_7d": y,
            "losses": {k: kl(y, p) for k, p in preds.items()},
        })
    deck_id = hashlib.sha256(json.dumps([c["task_id"] for c in cards]).encode("utf-8")).hexdigest()[:16]
    payload = json.dumps({"deck": f"pv4-{variant}-{deck_id}", "cards": cards, "tags": tv.TAGS}, ensure_ascii=False,
                         separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return page.replace("__TRACE_PAYLOAD__", payload)


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def gain_cell(r, key):
    return f"{fmt(r[key])} [{fmt(r[key + '_lo'])}, {fmt(r[key + '_hi'])}]"


def write_csv(path: Path, rows: list[dict], overwrite: bool) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w" if overwrite else "x", encoding="utf-8", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def markdown(summary, steps, calib, tight, counts, notes, db) -> str:
    lines = [
        "# Prompt v4 on the prompt-dev set — EXPLORATORY",
        "",
        f"**{pv.SCOPE}.** Every number below is EXPLORATORY: the 309-task prompt-dev set (40 events, frozen at "
        "f98e818) was used to compare up to eight logged variants, so it is not a held-out estimate.",
        "",
        "Gains are paired KL differences in nats, reference minus arm (positive favours the arm), with 95% CIs from "
        "an event-clustered bootstrap (seed 404, 10,000 resamples). λ for shrinkage is the existing train-fold P→B "
        "value from the Prompt 1 re-score (9828cbb), never refit on dev. V6 rows use the bound-aware baselines "
        "(B and V clipped into the bound); V6 and V7 cover only their qualifying tasks.",
        "",
        "## Arms",
        "",
        "| Label | Arm | Tasks | Events | Mean KL | Gain vs B [95% CI] | Gain vs V [95% CI] | Dir. acc vs B | "
        "Dir. acc vs as-of | Mean move / truth move | LOOP | INVALID | Think words med / p95 | GPU s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary:
        lines.append(
            f"| {LABEL} | {r['arm']} (vs {r['ref_B']}, {r['ref_V']}) | {r['tasks']} | {r['events']} | {fmt(r['mean_kl'])} | "
            f"{gain_cell(r, 'gain_vs_B')} | {gain_cell(r, 'gain_vs_V')} | "
            f"{fmt(r['direction_acc_vs_B'], 3)} (n={r['direction_n_vs_B']}) | "
            f"{fmt(r['direction_acc_vs_asof'], 3)} (n={r['direction_n_vs_asof']}) | "
            f"{fmt(r['mean_abs_move'], 3)} / {fmt(r['mean_abs_truth_move'], 3)} | {fmt(r.get('loop_rate'), 3)} | "
            f"{fmt(r.get('invalid_rate'), 3)} | {fmt(r.get('thinking_words_median'), 0)} / "
            f"{fmt(r.get('thinking_words_p95'), 0)} | {fmt(r.get('gpu_seconds'), 0)} |")
    lines += ["", "## Steps (later minus earlier; positive = the later variant has lower KL)", "",
              "| Label | Step | Tasks | Events | Gain [95% CI] | Note |", "| --- | --- | --- | --- | --- | --- |"]
    for s in steps:
        lines.append(f"| {LABEL} | {s['later']} vs {s['earlier']} | {s['tasks']} | {s['events']} | "
                     f"{fmt(s['gain'])} [{fmt(s['lo'])}, {fmt(s['hi'])}] | {s['note']} |")
    if tight:
        lines += ["", "## V6 by bound tightness (|nearest bound − B| terciles)", "",
                  "| Label | Tercile | Range | Step | Tasks | Events | Gain [95% CI] |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for s in tight:
            lines.append(f"| {LABEL} | {s['tercile']} | {s['tightness_range']} | {s['later']} vs {s['earlier']} | "
                         f"{s['tasks']} | {s['events']} | {fmt(s['gain'])} [{fmt(s['lo'])}, {fmt(s['hi'])}] |")
    lines += ["", "## Calibration of the primary arms (10 equal-width bins of the forecast)", ""]
    for arm, rows in calib.items():
        lines += [f"**{arm}** ({LABEL})", "", "| Bin | n | Mean forecast | Mean truth (t+7 price) |",
                  "| --- | --- | --- | --- |"]
        lines += [f"| {r['bin']} | {r['n']} | {fmt(r['mean_forecast'], 3)} | {fmt(r['mean_truth'], 3)} |" for r in rows]
        lines.append("")
    lines += ["## Coverage and settings", "", "```json", json.dumps(counts, indent=2), "```", ""]
    lines += [f"- {n}" for n in notes]
    lines += ["", f"pm.db SHA-256 before and after scoring: {db['before']} / {db['after']}.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--queue", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    inputs = pv.load_inputs()
    before = check_db("before prompt v4 scoring")
    truth = truth_table()
    after = check_db("after prompt v4 scoring")
    variants = pv.VARIANTS if args.queue else pv.SMOKE_VARIANTS
    run_dir = pv.QUEUE_DIR if args.queue else pv.SMOKE_DIR
    runs = load_runs(run_dir, variants)
    if args.smoke:
        ids = set(pv.smoke_task_ids(inputs))
        inputs = {t: inputs[t] for t in ids}
    arms = arm_rows(inputs, truth, runs)
    dev_all = set(inputs)
    summary = [metrics(a, arms[a], inputs, truth, runs, arms=arms)
               for a in ("B", "V", "V0", "V0→λ") if a in arms]
    for v in variants:
        if not runs.get(v):
            continue
        names = ([v, f"{v} raw"] if v in ("V5", "V6", "V7") else [v, f"{v}→λ"])
        if v == "V6":
            names += ["V6 clipped"]
        for name in names:
            refs = ("B∩bound", "V∩bound") if v == "V6" else ("B", "V")
            summary.append(metrics(name, arms[name], inputs, truth, runs, *refs, arms=arms))
        if v == "V7":
            summary.append(metrics("Framework", arms["Framework"], inputs, truth, runs, arms=arms))
    steps = []
    plan = [("V1", "V0", "sampling only (raw answers; V0 = v3c greedy P)"),
            ("V2", "V1", "ANCHOR EFFECT: same sampling and thinking, reference block removed"),
            ("V2→λ", "V1→λ", "same-setting shrunk ablation of the confounded C→B vs P→B contrast"),
            ("V3", "V2", "context v5: twin cap, deadlines, rules summaries, relations"),
            ("V4", "V3", "prompt v4 core: baseline B, procedure, rules, relevance wording, budget, loop stop"),
            ("V4→λ", "V3→λ", "same step after the fixed λ shrink"),
            ("V5", "V4→λ", "confidence-scaled shrink vs plain λ shrink (V5 also asks for confidence)"),
            ("V5 raw", "V4", "asking for confidence, before any shrink"),
            ("V1→λ", "V0→λ", "sampling only, both λ-shrunk")]
    for later, earlier, note in plan:
        if later in arms and earlier in arms:
            steps.append(step(later, earlier, arms, inputs, truth, note=note))
    if "V6" in arms and "V5" in arms:
        sub = set(arms["V6"])
        steps.append(step("V6", "V5", arms, inputs, truth, subset=sub, note="bound hint, qualifying tasks only"))
        steps.append(step("V6", "B∩bound", arms, inputs, truth, subset=sub, note="vs bound-aware B"))
        steps.append(step("V6 clipped", "V6", arms, inputs, truth, subset=sub, note="clipping V6 into the bound"))
    if "V7" in arms and "V5" in arms:
        sub = set(arms["V7"])
        steps.append(step("V7", "V5", arms, inputs, truth, subset=sub, note="framework hint, covered tasks only"))
        steps.append(step("V7", "Framework", arms, inputs, truth, subset=sub, note="vs the raw framework value"))
    calib = {a: calibration(arms[a], truth) for a in ("V0", *[v for v in variants if v in arms])}
    tight = tightness_split(arms, inputs, truth)
    manifest = json.loads((pv.RUN_DIR / "inputs_manifest.json").read_text(encoding="utf-8"))
    headers = {v: json.loads((run_dir / f"{v}.jsonl").open(encoding="utf-8").readline())
               for v in variants if (run_dir / f"{v}.jsonl").exists()}
    notes = [
        f"Sampling (V1–V7): {pv.SAMPLING}, num_ctx {pv.NUM_CTX}, per-task seed int(sha256(task_id|variant)[:8],16) "
        "mod 2^31. v3c (V0) was greedy: temperature 0, seed 20261204, num_predict 4096, num_ctx 8192.",
        f"V1–V3 num_predict {pv.NUM_PREDICT_LONG} with no loop stop (LOOP = hit the length cap; the detector runs "
        f"passively). V4–V7 stop on a repeated {pv.LOOP_SPAN}-token span x{pv.LOOP_REPEATS} or thinking over "
        f"{pv.THINK_CAP} stream tokens (num_predict {pv.NUM_PREDICT_SHORT}); a stopped task outputs its baseline "
        "and counts as LOOP. Invalid replies output the baseline and count as INVALID.",
        f"Skip rule: a variant stops after {pv.SKIP_AFTER}+ tasks if LOOP or INVALID exceeds {pv.SKIP_RATE:.0%}.",
        "Driver per variant: " + "; ".join(f"{v}: {h.get('driver')}" for v, h in headers.items()),
        f"Prompt files SHA-256: {manifest['prompt_files_sha256']}",
        "Direction accuracy vs B: share of tasks where the arm and the t+7 truth sit on the same side of the "
        "baseline (both moved). Vs as-of: same side of the target's as-of price as the t+7 price.",
    ]
    if args.queue:
        RESULTS.mkdir(parents=True, exist_ok=True)
        out, overwrite = RESULTS, False
    else:
        out, overwrite = pv.SMOKE_DIR / "score", True
        out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", summary, overwrite)
    write_csv(out / "steps.csv", steps, overwrite)
    write_csv(out / "calibration.csv", [{"arm": a, **r} for a, rows in calib.items() for r in rows], overwrite)
    write_csv(out / "v6_tightness.csv", tight, overwrite)
    per_task = []
    for t in sorted(inputs):
        row = {"label": LABEL, "task_id": t, "event": inputs[t]["event"], "stratum": inputs[t]["stratum"],
               "truth_t7": truth[t]["y"]}
        for a, preds in arms.items():
            if t in preds:
                row[f"p_{a}"] = preds[t]
        for v, recs in runs.items():
            if t in recs:
                row[f"status_{v}"] = recs[t]["status"]
        per_task.append(row)
    write_csv(out / "per_task.csv", per_task, overwrite)
    doc = markdown(summary, steps, calib, tight, manifest["counts"], notes, {"before": before, "after": after})
    doc_path = DOC if args.queue else out / "PROMPT_V4_SMOKE_results.md"
    with doc_path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as dest:
        dest.write(doc)
    deck_dir = DECKS if args.queue else out / "decks"
    deck_dir.mkdir(parents=True, exist_ok=True)
    for v in variants:
        if runs.get(v):
            (deck_dir / f"{v}.html").write_text(deck_html(v, inputs, truth, runs[v], arms), encoding="utf-8")
    print(f"Wrote {doc_path} and decks in {deck_dir}")


if __name__ == "__main__":
    main()
