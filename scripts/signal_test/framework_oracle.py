"""Train-only, post-hoc signal context and framework diagnostic. No model calls."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np

from implied.context.v4 import (
    OTHER, OTHER_LEVEL_OTHER_DEADLINE, SAME_Q_OTHER_DEADLINE, Contract, build_context, market_shape, partition_roster, render,
)
from implied.data.models import to_ts
from implied.data.store import MarketStore
from implied.forecaster.shrinkage import STRATA
from implied.forecaster.world import DAY, PriceCache, View
from implied.frameworks import FRAMEWORK_RELATIONS, forecast
from implied.priors.conditional_base_rate import (
    BANDS, FOLD_SEED, LEVELS, N_FOLDS, ClassFeatures, blend_probability, cross_fitted_blend, event_folds,
    fit_lambda, kl_vec,
)

from .baselines import OUT, ROOT, check_db
from .framework_audit import audit
from .rescore_priors import (
    fit_conditional, fmt, grouped, interval_on, load_frozen_rows, md_table, read_csv, verify_hash, write_csv,
)

DB = ROOT.parent / "pm.db"
SCOPE = "EXPLORATORY / POST-HOC; the frozen NO-GO stands"
BASELINE_MANIFEST_SHA256 = "2888e26cc42b31be0f22d74de104acd8598eb698a618f39694d6f3e8f869c449"
TRACE_SELECTION_SHA256 = "f80df989c5e4fa714de2870fc034faa5c733ad9314ebf6dfb55aca708f61fb32"
EXCLUDED_TESTS = (
    "tests/test_trace_viewer.py::test_actual_deck_has_forty_matched_p_prompts",
    "tests/test_data.py::test_kalshi_parser_dollars_and_cents",
    "tests/test_train_presets.py::test_sft_on_tiny_cpu_writes_an_adapter",
    "tests/test_train_presets.py::test_grpo_on_8_tasks_from_the_sft_adapter",
)
LEAK_FIELDS = (
    "sample", "variant", "framework", "group", "rank", "task_id", "event", "gain", "target_title", "target_deadline",
    "truth_t7", "p_B", "p_framework", "input_ids", "input_titles", "input_deadlines", "input_prices",
)


def load_memberships(rows):
    manifest_path = OUT / "baselines.json"
    verify_hash(manifest_path, BASELINE_MANIFEST_SHA256)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    baseline = OUT / "per_task.csv"
    verify_hash(baseline, manifest["per_task_sha256"])
    originals = {r["task_id"]: r for r in read_csv(baseline)}
    memberships = {}
    for row in rows:
        task = row["task_id"]
        old = originals[task]
        fields = ("target_id", "as_of", "event", "stratum", "n_clues", "p_base", "p_v12_clues")
        if any(row[key] != old[key] for key in fields):
            raise ValueError(f"Baseline metadata differs from v3c for {task}")
        clues = json.loads(old["clues"])
        if len(clues) != int(row["n_clues"]) or len({mid for mid, _ in clues}) != len(clues):
            raise ValueError(f"Invalid frozen clue membership for {task}")
        if any(mid == row["target_id"] or not mid.startswith("polymarket:") or not 0 <= strength <= 1
               for mid, strength in clues):
            raise ValueError(f"Invalid masked clue for {task}")
        memberships[task] = clues
    return memberships


def load_contracts(store):
    """Project exactly the contract fields approved for v4, with category for Part D."""
    rows = store.conn.execute(
        "SELECT id, title, rules, series, open_time, close_time, category FROM markets WHERE venue = ?",
        ("polymarket",),
    )
    contracts, categories, members = {}, {}, defaultdict(list)
    for mid, title, rules, series, opened, close, category in rows:
        contracts[mid] = Contract(mid, title, rules or "", series, opened, close)
        categories[mid] = (category or "").strip().casefold() or "uncategorized"
        if series:
            members[series].append(contracts[mid])
    return contracts, categories, members


def listed_at(contract, prices):
    evidence = (contract.open_time, prices.first_ts(contract.market_id))
    return min((time for time in evidence if time is not None), default=None)


def build_task(row, membership, prices, contracts, members):
    time = to_ts(row["as_of"])
    target = contracts[row["target_id"]]
    clues = [(contracts[mid], strength) for mid, strength in membership]
    for contract in [target, *(c for c, _ in clues)]:
        first = prices.first_ts(contract.market_id)
        if first is None or first > time:
            raise ValueError(f"{row['task_id']}: contract unavailable at as-of: {contract.market_id}")
    view = View(prices, time, target_id=target.market_id)
    context = build_context(view, target, clues)
    if any(clue.history.as_of is None for clue in context.clues):
        raise ValueError(f"{row['task_id']}: a frozen clue price is unavailable at as-of")
    listed_event = [contract for contract in members.get(target.series, ())
                    if (listed := listed_at(contract, prices)) is not None and listed <= time]
    roster = partition_roster(target, context.target.deadline, listed_event, time)
    return context, forecast(context.target, market_shape(target), context.clues, roster)


def read_truth_for_scoring(prices, rows, forecasts, recorded_losses):
    """Read hidden t+7 prices only after the framework predictions have been computed."""
    truth = np.array([prices.at(r["target_id"], to_ts(r["as_of"]) + 7 * DAY, max_age=2 * DAY) for r in rows],
                     dtype=float)
    if not np.isfinite(truth).all():
        raise ValueError("A frozen scoring target is missing")
    for arm, predictions in forecasts.items():
        have = np.isfinite(predictions)
        if not np.allclose(kl_vec(truth[have], predictions[have]), recorded_losses[arm][have], rtol=0, atol=1e-12):
            raise ValueError(f"t+7 losses disagree with the frozen {arm} scores")
    return truth


def seeded_samples(rows, dev, memberships):
    dev_ids = set(dev["task_ids"])
    dev_rows = sorted((r for r in rows if r["task_id"] in dev_ids), key=lambda r: r["task_id"])
    rng = random.Random(dev["seed"])
    pairs = []
    for stratum in sorted(STRATA):
        choices = [(row["task_id"], i, mid) for row in dev_rows if row["stratum"] == stratum
                   for i, (mid, _) in enumerate(memberships[row["task_id"]])]
        pairs.extend(rng.sample(sorted(choices), 20))
    targets = {r["target_id"]: r for r in reversed(dev_rows)}
    clues = {mid: r for r in reversed(dev_rows) for mid, _ in memberships[r["task_id"]] if mid not in targets}
    rng = random.Random(dev["seed"])
    dates = [(mid, targets[mid]["as_of"]) for mid in rng.sample(sorted(targets), 20)]
    dates += [(mid, clues[mid]["as_of"]) for mid in rng.sample(sorted(clues), 20)]
    examples = random.Random(dev["seed"]).sample([r["task_id"] for r in dev_rows], 3)
    return pairs, dates, examples


def route_frameworks(raw, truth, v, folds):
    """Choose by other-event-fold mean gain vs V, grouped by the triggering relation."""
    families = defaultdict(list)
    for name, relation in FRAMEWORK_RELATIONS.items():
        families[relation].append(name)
    gains = {name: kl_vec(truth, v) - kl_vec(truth, p) for name, p in raw.items()}
    choice = np.full(len(truth), "V", dtype=object)
    output = v.copy()
    fits = []
    for fold in range(N_FOLDS):
        selected = []
        for relation, names in families.items():
            ranking = []
            for name in names:
                train = (folds != fold) & np.isfinite(gains[name])
                if train.any():
                    mean = float(gains[name][train].mean())
                    ranking.append((mean, name))
                    fits.append({"fold": fold, "relation": relation, "framework": name,
                                 "train_tasks": int(train.sum()), "gain_over_v": mean})
            if ranking and max(ranking)[0] > 0:
                selected.append(max(ranking))
        for _, name in sorted(selected):
            take = (folds == fold) & np.isfinite(raw[name])
            output[take] = raw[name][take]
            choice[take] = name
    return output, choice, fits


def best_framework(raw, truth):
    """Outcome-informed ceiling on the union of applicable frameworks."""
    names = list(raw)
    forecasts = np.stack(list(raw.values()))
    losses = kl_vec(truth, forecasts)
    best = np.argmin(np.where(np.isfinite(losses), losses, np.inf), axis=0)
    cols = np.arange(len(truth))
    chosen = forecasts[best, cols]
    return chosen, np.where(np.isfinite(chosen), np.array(names)[best], "")


def score_subset(candidates, predictions, truth, events, folds, features):
    """Fit and score each variant within one deadline-source sensitivity universe."""
    raw = candidates
    b, v = predictions["B"], predictions["V"]
    shrunk, fits = {}, []
    for name, p in raw.items():
        available = np.isfinite(p)
        values = p.copy()
        for fold in range(N_FOLDS):
            train = available & (folds != fold)
            test = available & (folds == fold)
            lam = fit_lambda(truth[train], p[train], b[train]) if train.any() else 0.0
            values[test] = blend_probability(p[test], b[test], lam)
            fits.append({"fold": fold, "arm": name, "prior": "B", "lambda": lam,
                         "k": "", "train_tasks": int(train.sum())})
        shrunk[name] = values

    arms = {("raw", name): p for name, p in raw.items()} | {("shrink_to_B", name): p for name, p in shrunk.items()}
    choices = {}
    for label, values in (("raw", raw), ("shrink_to_B", shrunk)):
        oracle, choices[label] = best_framework(values, truth)
        arms[label, "ORACLE"] = oracle
        arms[label, "ORACLE with V fallback"] = np.where(np.isfinite(oracle), oracle, v)
    router, choices["router"], router_fits = route_frameworks(raw, truth, v, folds)
    arms["raw", "Router"] = router
    arms["raw", "Router on routed tasks"] = np.where(choices["router"] != "V", router, np.nan)

    for arm in ("P", "HP"):
        predictions[f"{arm}→B"], lambdas = cross_fitted_blend(truth, predictions[arm], b, folds)
        fits.extend({"fold": fold, "arm": arm, "prior": "B", "lambda": lam, "k": "",
                     "train_tasks": int(np.count_nonzero(np.isfinite(predictions[arm]) & (folds != fold)))}
                    for fold, lam in enumerate(lambdas))
    conditional, levels, class_fits, _ = fit_conditional(features, events, truth, predictions, folds)
    return arms, choices, fits + class_fits, router_fits, conditional, levels


def counts(mask, events):
    return int(mask.sum()), int(len(set(events[mask])))


def summarize_frameworks(arms, truth, b, v, events, groups, results):
    b_loss, v_loss = kl_vec(truth, b), kl_vec(truth, v)
    metrics = []
    for (variant, name), p in arms.items():
        loss = kl_vec(truth, p)
        moved = np.isfinite(p) & (np.abs(p - b) >= 0.02 - 1e-12)
        correct = (np.sign(p - b) == np.sign(truth - b)) & (truth != b)
        for group, mask in groups.items():
            covered = mask & np.isfinite(p)
            tasks, n_events = counts(covered, events)
            all_tasks, all_events = counts(mask, events)
            moved_tasks = int(np.count_nonzero(mask & moved))
            correct_tasks = int(np.count_nonzero(mask & moved & correct))
            floor = (sum(results[i][name].explanation.get("floor_removed", 0) > 0 for i in np.flatnonzero(mask))
                     if name in {"F-LADDER", "F-COMBINED"} else 0)
            metrics.append({
                "variant": variant, "framework": name, "group": group, "tasks": tasks, "events": n_events,
                "group_tasks": all_tasks, "group_events": all_events, "coverage": tasks / all_tasks if all_tasks else "",
                "moved": moved_tasks, "direction_correct": correct_tasks,
                "direction_accuracy": correct_tasks / moved_tasks if moved_tasks else "",
                "floor_filter_fired": floor,
                **{f"{reference}_{key}": val for reference, ref_loss in (("B", b_loss), ("V", v_loss))
                   for key, val in interval_on(ref_loss - loss, events, mask).items() if key in ("mean", "lo", "hi")},
            })
    return metrics


def summarize_class(conditional, truth, predictions, events, groups, status):
    losses = {name: kl_vec(truth, p) for name, p in (predictions | conditional).items()}
    contrasts = [("B", "class")] + [(ref, name) for name in conditional if name != "class" for ref in ("B", "V")]
    results = []
    for group in ("all", "dev", "holdout"):
        mask = groups[group]
        for ref, name in contrasts:
            delta = losses[ref] - losses[name]
            arm = name.split("→")[0]
            fallback = int(np.count_nonzero(mask & np.isfinite(delta) & (status[arm] != "valid"))) if arm in status else ""
            results.append({"group": group, "reference": ref, "arm": name, **interval_on(delta, events, mask),
                            "fallbacks": fallback})
    return results


def leak_rows(metrics, arms, results, rows, contexts, truth, b, groups):
    """List the largest wins whenever B gain exceeds 0.10 with positive lower bound."""
    leaks = []
    for metric in metrics:
        variant, name, group = (metric[k] for k in ("variant", "framework", "group"))
        if (name not in FRAMEWORK_RELATIONS or group not in {"all", "dev", "holdout"}
                or metric["B_mean"] is None or metric["B_mean"] <= 0.10 or metric["B_lo"] <= 0):
            continue
        p = arms[variant, name]
        gains = kl_vec(truth, b) - kl_vec(truth, p)
        available = np.flatnonzero(groups[group] & (gains > 0))
        largest = sorted(available, key=lambda i: (-gains[i], rows[i]["task_id"]))[:20]
        for rank, i in enumerate(largest, 1):
            estimate = results[i][name]
            used = estimate.explanation.get("clues", [])
            visible = {c.market_id: c for c in contexts[i].clues}
            evidence = [visible[mid] for mid in used]
            leaks.append({"variant": variant, "framework": name, "group": group, "rank": rank,
                          "task_id": rows[i]["task_id"], "event": rows[i]["event"], "gain": gains[i],
                          "target_title": contexts[i].target.title, "target_deadline": contexts[i].target.deadline.date,
                          "truth_t7": truth[i], "p_B": b[i], "p_framework": p[i], "input_ids": "|".join(used),
                          "input_titles": " | ".join(c.title for c in evidence),
                          "input_deadlines": "|".join(c.deadline.date or "" for c in evidence),
                          "input_prices": "|".join(str(c.history.as_of) for c in evidence)})
    return leaks


def feature_for(context, category):
    days = context.target.deadline.days
    band = ("unknown" if days is None else
            next(label for limit, label in zip((7, 30, 90, 180, np.inf), BANDS) if days <= limit))
    return ClassFeatures(category, band, context.target.market_type)


def source_rows(contexts, outputs, events, groups):
    records = []
    for group, mask in groups.items():
        selected = [contexts[i] for i in np.flatnonzero(mask)]
        targets = Counter(c.target.deadline.source for c in selected)
        clues = Counter(x.deadline.source for c in selected for x in c.clues)
        relations = Counter(relation for context in selected for relation in {c.relation for c in context.clues})
        guesses = [outputs[i] for i in np.flatnonzero(mask)]
        records.append({
            "group": group, "tasks": len(selected), "events": counts(mask, events)[1],
            **{f"target_{source}": targets[source] for source in ("title", "rules", "close_time", None)},
            "target_close_time_share": targets["close_time"] / len(selected) if selected else "",
            "clue_rows": sum(clues.values()),
            **{f"clue_{source}": clues[source] for source in ("title", "rules", "close_time", None)},
            "target_disagreements_gt_3d": sum(c.target.deadline.differs_from_close_time for c in selected),
            "tasks_with_any_disagreement_gt_3d": sum(c.target.deadline.differs_from_close_time or
                                                    any(x.deadline.differs_from_close_time for x in c.clues)
                                                    for c in selected),
            "identical_title_trap_tasks": sum(any(x.title == c.target.title and x.relation == SAME_Q_OTHER_DEADLINE
                                                  for x in c.clues) for c in selected),
            **{f"tasks_with_{relation}": relations[relation] for relation in dict.fromkeys(FRAMEWORK_RELATIONS.values())},
            "incomplete_partition_tasks": sum(x["F-PARTITION"].explanation.get("reason") == "missing_siblings"
                                              for x in guesses),
            "multiple_applicable_framework_tasks": sum(sum(v.probability is not None for v in x.values()) > 1
                                                        for x in guesses),
        })
    return records


def _probability(value):
    return value if np.isfinite(value) else ""


def task_results(rows, contexts, outputs, features, groups, truth, folds, predictions, arms, choices,
                 conditional, levels):
    records = []
    for i, (row, c, result, features_i) in enumerate(zip(rows, contexts, outputs, features, strict=True)):
        identical = [x.market_id for x in c.clues if x.title == c.target.title and x.relation == SAME_Q_OTHER_DEADLINE]
        records.append({
            **{key: row[key] for key in ("task_id", "target_id", "as_of", "event", "stratum")},
            "group": "dev" if groups["dev"][i] else "holdout", "fold": folds[i],
            **{f"target_deadline_{field}": value for field, value in asdict(c.target.deadline).items()},
            "clue_disagreements_gt_3d": sum(x.deadline.differs_from_close_time for x in c.clues),
            "clue_close_time_only": sum(x.deadline.source == "close_time" for x in c.clues),
            "identical_title_clues": "|".join(identical),
            "category": features_i.category, "days_band": features_i.days, "market_type": features_i.kind,
            "class_lookup": LEVELS[levels[i]], "truth_t7": truth[i],
            **{f"p_{name}": _probability(p[i]) for name, p in (predictions | conditional).items()},
            **{f"p_{variant}_{name}": _probability(p[i]) for (variant, name), p in arms.items()},
            **{f"chosen_{variant}": items[i] for variant, items in choices.items()},
            **{f"{name}_explanation": json.dumps(estimate.explanation, ensure_ascii=False)
               for name, estimate in result.items()},
        })
    return records


def _source_table(records):
    return md_table(("Deadline sample", "Group", "Tasks", "Events", "Title", "Rules", "close_time", "Missing",
                     "Target disagreements >3d", "Any disagreement >3d", "Identical-title tasks"), (
        (r["sample"], r["group"], r["tasks"], r["events"], r["target_title"], r["target_rules"],
         f"{r['target_close_time']} ({r['target_close_time_share']:.1%})", r["target_None"],
         r["target_disagreements_gt_3d"], r["tasks_with_any_disagreement_gt_3d"], r["identical_title_trap_tasks"])
        for r in records if r["group"] in ("all", "dev", "holdout")
    ))


def _framework_table(metrics):
    return md_table(("Deadline sample", "Run", "Framework", "Group", "Covered tasks / total", "Events",
                     "Gain vs B [95% CI]", "Gain vs V [95% CI]", "Direction vs B", "Floor fired"), (
        (r["sample"], r["variant"], r["framework"], r["group"], f"{r['tasks']}/{r['group_tasks']}", r["events"],
         fmt(r, "B_"), fmt(r, "V_"), f"{r['direction_correct']}/{r['moved']} ({r['direction_accuracy']:.1%})"
         if r["moved"] else "—", r["floor_filter_fired"] if r["variant"] == "raw" else "—")
        for r in metrics if r["group"] in ("all", "dev", "holdout")
    ))


def _strata_table(metrics):
    strata = defaultdict(dict)
    for r in metrics:
        if r["variant"] == "raw" and r["group"] in STRATA:
            strata[r["sample"], r["framework"]][r["group"]] = (
                f"{r['tasks']}/{r['group_tasks']} tasks, {r['events']}/{r['group_events']} events")
    return md_table(("Deadline sample", "Framework", *STRATA), (
        (sample, arm, *(block[stratum] for stratum in STRATA)) for (sample, arm), block in strata.items()
    ))


def _applicability_table(source):
    relations = tuple(dict.fromkeys(FRAMEWORK_RELATIONS.values()))
    return md_table(("Deadline sample", "Same question, other date", "Same date, other level",
                     "Sibling clue", "Other level and date", "Incomplete partitions", "Multiple frameworks"), (
        (r["sample"], *(r[f"tasks_with_{relation}"] for relation in relations),
         r["incomplete_partition_tasks"], r["multiple_applicable_framework_tasks"])
        for r in source if r["group"] == "all"
    ))


def _class_table(gains):
    by_key = {(r["sample"], r["group"], r["arm"], r["reference"]): r for r in gains}
    return md_table(("Deadline sample", "Group", "Arm", "Tasks", "Events", "Fallbacks",
                     "Gain vs B [95% CI]", "Gain vs V [95% CI]"), (
        (r["sample"], r["group"], r["arm"], r["n"], r["clusters"], str(r["fallbacks"]) or "—", fmt(r),
         fmt(v) if (v := by_key.get((r["sample"], r["group"], r["arm"], "V"))) else "—")
        for r in gains if r["reference"] == "B"
    ))


def _worked_examples(ids, contexts, guesses):
    sections = []
    for card, task_id in ids.items():
        ctx = contexts[task_id]
        evidence = [c for i, c in enumerate(ctx.clues)
                    if c.relation in FRAMEWORK_RELATIONS.values() or (card == 3 and i in (4, 5, 6))]
        sections.extend((
            f"### Card {card} — {ctx.target.title}",
            f"As of {ctx.as_of}, the target is {ctx.target.market_type} with deadline {ctx.target.deadline.date} "
            f"({ctx.target.deadline.source}, {ctx.target.deadline.days} days).",
            md_table(("Input title", "Relation", "Deadline", "Days", "Level", "As-of p"), (
                (c.title, c.relation, c.deadline.date, c.deadline.days, c.threshold or "—", c.history.as_of)
                for c in evidence)),
            md_table(("Framework", "Estimate", "Calculation or reason"), (
                (name, f"{estimate.probability:.6f}" if estimate.probability is not None else "—",
                 estimate.explanation.get("reason") or _worked_calculation(name, estimate.explanation))
                for name, estimate in guesses[task_id].items())),
        ))
    return "\n\n".join(sections)


def _worked_calculation(name, detail):
    if name == "F-DEADLINE-ON":
        return f"Multiply the clue log odds by {detail['factor']:.4f} and apply sigmoid."
    if name == "F-COMBINED":
        transferred = ", ".join(f"{p:.5f}" for p in detail["transferred"].values())
        return (f"Transfer each Gold rung to the {detail['target_days']}-day horizon. "
                f"Transferred prices are {transferred} in input order. "
                f"The ladder gives log odds {detail['log_odds']:.5f} by {detail['method']}.")
    return json.dumps(detail, ensure_ascii=False)


def _context_report(source, audits, ids, examples, contexts, seed):
    relations, deadlines, rel_confusion, deadline_confusion = audits
    mismatches = [r for r in relations if r["expected"] != r["actual"]]
    correct_dates = sum((r["expected_date"], r["expected_source"]) == (r["actual_date"], r["actual_source"])
                        for r in deadlines)
    summary = md_table(("Hand label", "Code label", "Rows"),
                       ((r["expected"], r["actual"], r["rows"]) for r in rel_confusion))
    date_summary = md_table(("Hand source", "Code source", "Rows"),
                            ((r["expected"], r["actual"], r["rows"]) for r in deadline_confusion))
    mismatch_text = "\n".join(f"- Row {r['row']}. {r['review_note']} Code gave `{r['actual']}`."
                              for r in mismatches)
    full = source[0]
    renders = "\n\n".join(f"### {label} — {task_id}\n\n```text\n{render(contexts[task_id])}\n```"
                           for label, task_id in [
                               *((f"Card {card}", tid) for card, tid in ids.items()),
                               *((f"Seeded dev task {i}", tid) for i, tid in enumerate(examples, 1)),
                           ])
    return f"""# Signal context v4

## Data decision

Step 1 treated all close dates as unknown because pm.db has no timestamped history of close-time or rules edits. For Step 2, the architecture chat and Arjun approved using the stated deadline. Parse the title first, then the rules, then fall back to `markets.close_time`. A stated date wins when it differs from close_time by more than three calendar days and the task receives a flag when this occurs on its target or any clue. Titles and rules as stored are allowed because they are written at creation and edits are rare. Undated wording edits and the unversioned fallback close time remain residual look-ahead risks.

The contract query projects IDs, series, opening time, title, rules, category and close_time. Category is used for Part D only. Snapshot columns `last_price`, `bid`, `ask`, `volume`, `resolve_time`, `outcome` and `raw` supply no model or framework inputs. Polymarket price rows have NULL bid, ask and volume. The liquidity field stays `None` for Polymarket and is available in the schema for Kalshi.

{full['target_close_time']} of {full['tasks']} targets ({full['target_close_time_share']:.2%}) use close_time only. Among {full['clue_rows']} clue rows, {full['clue_title']} use title, {full['clue_rules']} use rules, {full['clue_close_time']} use close_time and {full['clue_None']} have no parsed or fallback date. Sensitivity tables in the oracle report remove tasks whose **target** is close_time-only and refit on the retained tasks using the same outer event-fold assignments. Retained clues can still use close_time. The per-task CSV records how many did and which tasks have target or clue disagreements.

## Schema and rules

| Scope | Fields and rules |
| --- | --- |
| Context | UTC as-of calendar date, target and ordered clues. The frozen clue membership and strength come from the v3 baseline CSV. |
| Target and clue | Market ID, title, ISO deadline, source, integer calendar days from as-of, >3-day disagreement flag, rules summary, truncation flag and frozen Step 1 market type. |
| Clue | Frozen strength, relation, underlying key, threshold, unit, direction, prices as-of and 7 and 30 days earlier, and liquidity. Prices use the existing four-day freshness limit on each historical request. Missing prices are `None`. |
| Masked fields | The target carries its identification and a–c metadata. Its prices, price history and base rate are absent. Forecasting code derives the target threshold and direction from the same text and checks an as-of list of event members for partition completeness. |

The deadline parser handles month/day, month-end, ISO dates, month/day/year, calendar-year windows and exclusive “before” deadlines. It anchors yearless dates to explicit compatible years in the rules or the next matching calendar date from opening. Date ranges in resolution clauses contribute their end. Scheduled election dates use the last round explicitly scheduled in the rules when the title identifies an election. Relative dates without a parseable absolute anchor fall back to close_time. The month-end day remains the stated calendar date for a month-end title, including futures whose contract may observe the final trading session.

The rules summary keeps the opening sentence and subsequent sentences containing dates, thresholds, or wording that resolves to No if a condition holds. It preserves order and cuts the summary to a maximum of 300 characters including the ellipsis.

Same-question relations compare date-stripped titles or compatible subject and event template metadata. Threshold relations require a common underlying, direction and unit, and distinguish equal from different deadlines. Same-event alternatives require resolution language establishing mutual exclusivity for `SIBLING`. Same-family labels cover recognized recurring templates with different subjects, including launch and FDV ladders. Distinct futures contracts such as Gold and Silver retain distinct keys. Unmatched clues are `OTHER`. Partition eligibility checks for a catch-all or two-way resolution language and a complete list of listed siblings.

## Seeded hand checks

The frozen dev sample used seed {seed}. The relation review drew 20 ordered clue rows per task stratum from sorted rows, for 80 total. The deadline review drew 20 unique dev targets and 20 unique clue markets outside those targets, taking the first occurrence of each market in sorted task order. I read titles and rules to assign the reference labels. The relation sample drew no positive rows for `SAME_Q_OTHER_DEADLINE`, `SAME_DEADLINE_OTHER_LEVEL` or `SIBLING`. The required cards and fixed tests give separate targeted checks.

Relations matched on {len(relations) - len(mismatches)}/{len(relations)} rows. The error rate remained below the 10% revision trigger and the relation rules were frozen after review.

{summary}

{mismatch_text}

Deadlines and sources matched on {correct_dates}/{len(deadlines)} markets.

{date_summary}

On card 32 the exact-title China clue is `SAME_Q_OTHER_DEADLINE` with June 30, 2026 from the rules, versus December 31, 2026 for the target. On card 5 the NVIDIA December 31 clue is `SAME_Q_OTHER_DEADLINE`. On card 3 the Gold $6,000 December clue is `OTHER_LEVEL_OTHER_DEADLINE`, and all Silver clues are `OTHER`.

The row-level labels and rules summaries are in the [audit CSVs](../../eval/signal_test/frameworks/).

## Rendered masked contexts

{renders}
"""


def _oracle_report(n_tasks, source, metrics, class_gains, leaks, worked, before, after):
    all_sources = source[0]
    headline = {(r["variant"], r["framework"]): r for r in metrics
                if r["sample"] == "all_deadline_sources" and r["group"] == "all"}
    framework_n = headline["raw", "ORACLE"]["tasks"]
    router = headline["raw", "Router"]
    all_class = next(r for r in class_gains if r["sample"] == "all_deadline_sources"
                     and r["group"] == "all" and r["arm"] == "class")
    triggers = Counter((r["sample"], r["variant"], r["framework"], r["group"]) for r in leaks)
    leak_report = ("No comparison triggered the review threshold." if not leaks else
                   f"{len(triggers)} comparisons triggered. Up to 20 positive wins per comparison follow. "
                   "The CSV includes input titles, deadlines and prices for review.")
    for key in triggers:
        sample, variant, arm, group = key
        leak_report += f"\n\n### {sample} / {variant} / {arm} / {group}\n\n" + md_table(
            ("Rank", "Task", "Target", "Gain", "Inputs"),
            ((r["rank"], r["task_id"], r["target_title"], f"{r['gain']:.4f}", r["input_ids"])
             for r in leaks if (r["sample"], r["variant"], r["framework"], r["group"]) == key))
    return f"""{SCOPE}

# Framework ceiling on the frozen signal cohort

- An applicable framework supplied an estimate on {framework_n:,} of {all_sources['tasks']:,} masked train tasks.
- The raw ORACLE gained {fmt(headline['raw', 'ORACLE'], 'B_')} nats over B on those covered tasks.
- The cross-fitted router gained {fmt(router, 'V_')} nats over V across the cohort.
- {all_sources['identical_title_trap_tasks']} tasks had an identical-title clue with a different deadline, and {all_sources['target_close_time']} target deadlines came from close_time only.
- With deadline bands, the conditional class prior gained {fmt(all_class)} nats over B.

## Cohort and method

The cohort contains {n_tasks:,} D-32 train tasks. Dev and holdout are the two partitions of the frozen Step 1 prompt-development draw within train. Gains are mean paired seven-day target-price KL improvements in nats. Positive numbers favor the forecast. Percentile intervals resample whole events using 2,000 draws and seed 0, holding the fitted predictions fixed. One-event intervals reflect that event alone. B is the frozen stratum base rate. V is the frozen v1.2 clues-only forecast.

The five Step 1 event folds use seed {FOLD_SEED}. Framework shrinkage picks the same lambdas from 0 to 1.50 by 0.01 in log odds, minimizing KL on the other four folds where the framework applies. A fold with no applicable training examples uses B for its shrunk output. The no-close_time sensitivity removes tasks with a close_time-only target before fitting and scoring, using the same outer fold assignments. Fitted rows for other folds may include internal holdout events. Direction accuracy counts moves of at least 0.02 from B toward the observed seven-day price. An equal observed price and B counts as incorrect on a move.

F-DEADLINE-BY uses the nearest visible deadline on either side and weights transferred log odds by inverse log-horizon distance. F-DEADLINE-ON uses the nearest eligible deadline in log days. F-LADDER pools duplicate levels, fits monotone log odds on log thresholds and counts a floor activation when it drops rungs priced at most 0.06 beyond the last reliable rung on the low-probability side. The activation count includes abstentions. F-PARTITION requires a complete, exhaustive same-event roster with all other sibling prices on the frozen clue list. F-COMBINED is experimental. It transfers the off-date rungs to the target date before applying the threshold fit and floor rule.

The ORACLE chooses the lowest-loss applicable framework per task using the scored outcome. It is an optimistic, unachievable selection ceiling on covered tasks. The corresponding full-cohort row uses V on uncovered tasks. The router ranks framework families by mean gain over V in the other four folds within each relation. It retains a relation’s winner when its fitted mean is positive, and chooses the highest-ranked available winner when several relations qualify on a task. It uses V when none qualify. The routed-only row shows its actual framework coverage.

## Deadline sources and the identical-title trap

{_source_table(source)}

## Coverage and gains

The table below counts tasks with at least one clue of each triggering relation before testing framework applicability. Incomplete partitions had a rules-supported roster with at least one sibling missing from the frozen clues. The last column shows how many tasks offered the ORACLE a choice among two or more framework estimates.

{_applicability_table(source)}

{_framework_table(metrics)}

### Coverage by stratum

{_strata_table(metrics)}

## Worked examples

{worked}

## Leak check

The review triggers when a framework’s gain over B exceeds 0.10 nats on its covered tasks and the event-bootstrap lower bound is positive. It tests both deadline universes, all/dev/holdout and raw/shrunk outputs. Triggered rows remain in the scores.

{leak_report}

## Part D — Conditional base rates with deadlines

The Step 1 method uses the seven-day truth mean in the outer training fold’s cells. The deadline bands are ≤7, 8–30, 31–90, 91–180 and >180 days. Cells with fewer than three events back off from category × days × type to type × days, type, and finally B. For `e` events the class mean receives weight `e/(e+k)`. Inner event CV chooses k from 2, 5, 10 and 20. P and HP keep their frozen probabilities, including scored fallback values. P→B→class and HP→B→class refit their first blend and class blend inside each outer training split. B and V retain the frozen values in both universes.

{_class_table(class_gains)}

## Reproduction and integrity

Run `python -m scripts.signal_test.framework_oracle` from the signal worktree with its `src` on `PYTHONPATH`. Use `--output-root` with a fresh directory within the worktree to reproduce checked-in artifacts. The scorer verifies its frozen inputs, opens the full pm.db path in read-only URI mode, projects allowlisted metadata and reads the hidden price only in scoring. See the [CSV outputs](../../eval/signal_test/frameworks/) and [context review](CONTEXT_V4.md).

- SHA-256 before `{before.upper()}`
- SHA-256 after `{after.upper()}`
"""


def _check_required_cards(ids, contexts):
    gold, nvidia, china = (contexts[ids[card]] for card in (3, 5, 32))
    china_first = china.clues[0]
    if ((china.as_of, china.target.deadline.date, china_first.deadline.date, china_first.relation)
            != ("2026-06-15", "2026-12-31", "2026-06-30", SAME_Q_OTHER_DEADLINE)
            or china_first.title != china.target.title):
        raise ValueError("Card 32's identical-title clue did not match the frozen check")
    if (nvidia.as_of != "2026-07-08" or nvidia.target.deadline.date != "2026-07-31" or not any(
            "NVIDIA" in c.title and c.deadline.date == "2026-12-31" and c.relation == SAME_Q_OTHER_DEADLINE
            for c in nvidia.clues)):
        raise ValueError("Card 5's December NVIDIA clue did not match the frozen check")
    silver = [c.relation for c in gold.clues if "Silver" in c.title]
    if (gold.as_of != "2026-05-15" or gold.target.deadline.date != "2026-06-30" or not silver or set(silver) != {OTHER}
            or not any("Gold" in c.title and c.threshold == 6000 and c.deadline.date == "2026-12-31"
                       and c.relation == OTHER_LEVEL_OTHER_DEADLINE for c in gold.clues)):
        raise ValueError("Card 3's Gold and Silver clues did not match the frozen check")


def run(output_root):
    output_root = output_root.resolve()
    if not output_root.is_relative_to(ROOT):
        raise ValueError("Write outputs inside the signal worktree")
    results_dir = output_root / "eval" / "signal_test" / "frameworks"
    docs_dir = output_root / "docs" / "build"
    csv_names = ("deadline_sources", "coverage_and_gains", "conditional_gains", "fold_fits", "router_fits",
                 "per_task", "relation_audit", "deadline_audit", "relation_confusion", "deadline_confusion", "leak_review")
    paths = {name: results_dir / f"{name}.csv" for name in csv_names}
    context_doc, oracle_doc = (docs_dir / name for name in ("CONTEXT_V4.md", "FRAMEWORKS_ORACLE.md"))
    for path in (*paths.values(), context_doc, oracle_doc):
        if path.exists():
            raise FileExistsError(path)

    before = check_db("before v4 framework run")
    try:
        rows, dev, frozen, recorded_losses, status, _ = load_frozen_rows()
        memberships = load_memberships(rows)
        trace_path = OUT / "trace_viewer_selection.json"
        verify_hash(trace_path, TRACE_SELECTION_SHA256)
        cards = {c["card"]: c["task_id"] for c in json.loads(trace_path.read_text(encoding="utf-8"))["cards"]
                 if c["card"] in (3, 5, 32)}
        pairs, dates, examples = seeded_samples(rows, dev, memberships)
        events, groups = grouped(rows, dev)
        folds = event_folds(events, k=N_FOLDS, seed=FOLD_SEED)
        with closing(MarketStore(DB, readonly=True)) as store:
            prices = PriceCache(store)
            contracts, categories, members = load_contracts(store)
            contexts, guesses = {}, {}
            for row in rows:
                tid = row["task_id"]
                contexts[tid], guesses[tid] = build_task(row, memberships[tid], prices, contracts, members)
            _check_required_cards(cards, contexts)
            audits = audit(contexts, contracts, pairs, dates)
            if sum(row["expected"] != row["actual"] for row in audits[0]) > 8:
                raise ValueError("The frozen relation audit exceeds 10% error")
            truth = read_truth_for_scoring(prices, rows, frozen, recorded_losses)

        ordered = list(contexts.values())
        outputs = list(guesses.values())
        features = [feature_for(c, categories[c.target.market_id]) for c in ordered]
        raw = {name: np.array([x[name].probability for x in outputs], dtype=float) for name in FRAMEWORK_RELATIONS}
        all_sources, metrics, class_gains, fits, router_fits, per_task, leaks = ([] for _ in range(7))
        retained = np.array([c.target.deadline.source != "close_time" for c in ordered])
        for sample, mask in (("all_deadline_sources", groups["all"]), ("exclude_close_time_targets", retained)):
            selected = np.flatnonzero(mask)
            picked_rows = [rows[i] for i in selected]
            picked_contexts = [ordered[i] for i in selected]
            picked_outputs = [outputs[i] for i in selected]
            picked_features = [features[i] for i in selected]
            picked_groups = {name: group[mask] for name, group in groups.items()}
            y, e, f = truth[mask], events[mask], folds[mask]
            predictions = {arm: frozen[arm][mask] for arm in ("B", "V", "P", "HP")}
            arms, choices, parameters, router_params, conditional, levels = score_subset(
                {name: p[mask] for name, p in raw.items()}, predictions, y, e, f, picked_features)
            b, v = predictions["B"], predictions["V"]
            stats = summarize_frameworks(arms, y, b, v, e, picked_groups, picked_outputs)
            scores = summarize_class(conditional, y, predictions, e, picked_groups,
                                     {arm: values[mask] for arm, values in status.items()})
            predictions_per_task = task_results(picked_rows, picked_contexts, picked_outputs, picked_features,
                                                picked_groups, y, f, predictions, arms, choices, conditional, levels)
            review = leak_rows(stats, arms, picked_outputs, picked_rows, picked_contexts, y, b, picked_groups)
            for dest, block in (
                (all_sources, source_rows(picked_contexts, picked_outputs, e, picked_groups)), (metrics, stats),
                (class_gains, scores), (fits, parameters), (router_fits, router_params),
                (per_task, predictions_per_task), (leaks, review),
            ):
                dest.extend({"sample": sample, **row} for row in block)
    finally:
        after = check_db("after v4 framework run")
    if before != after:
        raise ValueError("pm.db SHA-256 changed during the run")

    worked = _worked_examples(cards, contexts, guesses)
    documents = {
        context_doc: _context_report(all_sources, audits, cards, examples, contexts, dev["seed"]),
        oracle_doc: _oracle_report(len(rows), all_sources, metrics, class_gains, leaks, worked, before, after),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    tables = (all_sources, metrics, class_gains, fits, router_fits, per_task, *audits)
    for name, table in zip(csv_names[:-1], tables, strict=True):
        write_csv(paths[name], table)
    with paths["leak_review"].open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=LEAK_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(leaks)
    for path, document in documents.items():
        with path.open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(document)
    print(f"Scored {len(rows)} train tasks across {len(set(events))} events. Outputs in {results_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT, help="fresh destination for the generated artifacts")
    args = parser.parse_args()
    return run(args.output_root)


if __name__ == "__main__":
    main()
