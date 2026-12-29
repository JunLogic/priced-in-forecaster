"""Rescore the frozen D-32 train cohort from verified CSVs, with no model calls."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from implied.data.models import to_ts
from implied.forecaster.gates import BOOT_SEED, N_BOOT
from implied.forecaster.shrinkage import STRATA
from implied.forecaster.splits import SPLITS_V1, check_usable
from implied.forecaster.world import DAY
from implied.priors.conditional_base_rate import (
    FOLD_SEED, K_GRID, LEVELS, MARKET_TYPES, N_FOLDS, blend_probability, class_table,
    conditional_predictions, cross_fitted_blend, event_folds, fit_lambda, kl_vec, market_features,
    select_conditional_k,
)

from . import run_report, score_haiku_amended, score_think_v3c
from .baselines import OUT, ROOT, check_db, ci, open_world, sha256
from .full_run import CUTOFF, EVENTS, TASKS
from .think_common import ANCHOR_STATS, ANCHOR_TASKS, SCOPE

RESULTS = OUT / "priors_rescore"
DOC = ROOT / "docs" / "build" / "SIGNAL_PRIORS_RESCORE.md"
DEV = OUT / "prompt_dev_set.json"
DEV_COMMIT = "f98e818aaac325775ea8fa143bdd152c8977200c"
DEV_SHA256 = "0271617db7aaed02238f1134cec78413f7f8cd2440abf89ab635a01991f1b9ee"
AUDIT = RESULTS / "market_type_audit.csv"
AUDIT_SHA256 = "decbc84329e6c5b1d88ffa805cba4f9e2f85d582075ebedaed82d4b724b6e8e5"
MANIFESTS = (
    (score_think_v3c.PER_TASK, score_think_v3c.RESULT, "4c99d0f7dd9e958f96e5f95a7296ed06c8325e06"),
    (run_report.TASK_RESULTS, run_report.RESULTS, "5651e18ac0205aecf98ad79e2a25d4b77baf2c66"),
    (ANCHOR_TASKS, ANCHOR_STATS, "f83b36a16af5a6ff24a01389d63381d13a887280"),
    (score_haiku_amended.PER_TASK, score_haiku_amended.RESULTS, "4c99d0f7dd9e958f96e5f95a7296ed06c8325e06"),
)
BASE_ARMS = {
    "B": (0, "base"), "V": (0, "v12_clues"), "P": (0, "P"), "P0": (0, "P0"),
    "M": (1, "M"), "C": (1, "C"), "S": (1, "S"), "A0": (2, "A0"), "A": (2, "A"),
    "HP": (3, "HP"), "HP0": (3, "HP0"),
}
BLEND_ARMS = ("P", "P0", "C", "HP", "HP0")
CLASS_BLEND_INPUTS = ("P", "HP", "P→B", "HP→B")
Q2_CONTRASTS = (("B", "P"), ("B", "P→B"), ("B", "HP"), ("B", "HP→B"), ("B", "V"))
OUTPUT_FILES = ("q1_gains", "q2_mean_kl", "q2_contrasts", "q2_price_movement", "q3_gains",
                "fold_fits", "class_cells", "market_type_confusion", "per_task")


def verify_hash(path: Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"STOP: {path} SHA-256 {actual} differs from recorded {expected}")
    return actual


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def load_frozen_rows():
    check_usable("train")
    verify_hash(DEV, DEV_SHA256)
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    inputs = []
    hashes = {DEV.name: DEV_SHA256}
    for table, manifest, commit in MANIFESTS:
        frozen_blob = subprocess.check_output(["git", "show", f"{commit}:{manifest.relative_to(ROOT).as_posix()}"], cwd=ROOT)
        manifest_hash = hashlib.sha256(frozen_blob).hexdigest()
        hashes[manifest.name] = verify_hash(manifest, manifest_hash)
        expected = json.loads(manifest.read_text(encoding="utf-8"))["per_task_sha256"]
        hashes[table.name] = verify_hash(table, expected)
        rows = read_csv(table)
        index = {row["task_id"]: row for row in rows}
        if len(rows) != len(index):
            raise ValueError(f"Duplicate tasks in {table}")
        inputs.append(index)

    cohort, plain, anchor, haiku = inputs
    rows = list(cohort.values())
    events = {row["event"] for row in rows}
    dev_events = set(dev["events"])
    hp_ids = {row["task_id"] for row in rows if row["as_of"] > "2026-06-30"}
    if (len(cohort) != TASKS or len(events) != EVENTS or len(dev_events) != 40 or not dev_events <= events
            or plain.keys() != cohort.keys() or anchor.keys() != cohort.keys()
            or haiku.keys() != hp_ids or len(hp_ids) != 464 or len({row["event"] for row in haiku.values()}) != 116
            or dev["cohort_sha256"] != hashes[score_think_v3c.PER_TASK.name]
            or set(dev["task_ids"]) != {row["task_id"] for row in rows if row["event"] in dev_events}):
        raise ValueError("Cohort membership disagrees with the frozen inputs")

    train = next(split for split in SPLITS_V1 if split.name == "train")
    predictions = {a: np.full(TASKS, np.nan) for a in BASE_ARMS}
    losses = {a: np.full(TASKS, np.nan) for a in BASE_ARMS}
    status = {a: np.full(TASKS, "", dtype=object) for a in BLEND_ARMS}
    identity = ("task_id", "target_id", "as_of", "event", "stratum", "p_base", "p_v12_clues", "p_C")
    for i, row in enumerate(rows):
        task_id, day, target = (row[key] for key in ("task_id", "as_of", "target_id"))
        if (task_id != f"masked:{target}:{day}:h7" or row["scope"] != SCOPE or row["stratum"] not in STRATA
                or not target.startswith("polymarket:") or not CUTOFF <= day <= train.end
                or not train.start_ts <= to_ts(day) <= train.end_ts - 7 * DAY):
            raise ValueError(f"Task outside the registered D-32 train cohort: {task_id}")
        matching = [source.get(task_id) for source in inputs]
        for compared in matching:
            if compared is not None and any(row[key] != compared[key] for key in identity):
                raise ValueError(f"Frozen outputs disagree on task metadata or shared predictions: {task_id}")
        for arm, (source, column) in BASE_ARMS.items():
            record = matching[source]
            if record is None:
                continue
            p = float(record[f"p_{column}"])
            historical_loss = float(record[f"kl_{column}"])
            if not 0 <= p <= 1 or not np.isfinite(historical_loss):
                raise ValueError(f"Invalid recorded {arm} score for {task_id}")
            predictions[arm][i] = p
            losses[arm][i] = historical_loss
            if arm in status:
                state = record.get(f"status_{column}")
                if state is None:
                    flag = record[f"fallback_{column}"]
                    if flag not in ("True", "False"):
                        raise ValueError(f"Unknown fallback flag for {task_id} {arm}")
                    state = "fallback" if flag == "True" else "valid"
                status[arm][i] = state
    return rows, dev, predictions, losses, status, hashes


def read_scorer_data(rows):
    """Reconstruct masked targets with the task builder's two-day staleness rule."""
    world = open_world()
    try:
        targets, features, titles = [], [], []
        for row in rows:
            as_of = to_ts(row["as_of"])
            mid = row["target_id"]
            target = world.markets[mid]
            if (first := world.cache.first_ts(mid)) is None or first > as_of:
                raise ValueError(f"Contract text is unavailable at as-of: {row['task_id']}")
            # The frozen benchmark treats these listed-contract fields as static. Its snapshot has
            # no point-in-time close observations for these markets, so close_history is empty.
            features.append(market_features(target.category, target.title, target.rules, as_of, ()))
            titles.append(target.title)
            targets.append([world.cache.at(mid, t, max_age=2 * DAY) for t in (as_of, as_of + 7 * DAY)])
    finally:
        world.store.close()
    target_prices = np.asarray(targets, dtype=float)
    if not np.isfinite(target_prices[:, 1]).all():
        raise ValueError("A frozen seven-day scoring target is missing")
    return target_prices.T, features, titles


def fit_conditional(features, events, truth, predictions, folds):
    base = predictions["B"]
    conditional = np.empty_like(base)
    levels = np.empty(len(base), dtype=int)
    adjusted = {arm: np.full_like(base, np.nan) for arm in CLASS_BLEND_INPUTS}
    fits, tables = [], {}
    for fold in range(N_FOLDS):
        test = folds == fold
        train = ~test
        train_idx = np.flatnonzero(train)
        train_features = [features[i] for i in train_idx]
        events_train = events[train]
        inner = event_folds(events_train, k=N_FOLDS, seed=FOLD_SEED)
        k, train_priors, inner_losses = select_conditional_k(train_features, events_train, truth[train], base[train], inner)
        tables[fold] = class_table(features, events, truth, train_idx)
        test_features = [features[i] for i in np.flatnonzero(test)]
        conditional[test], levels[test] = conditional_predictions(test_features, base[test], tables[fold], k)
        fits.append({"fold": fold, "arm": "class", "prior": "B", "lambda": "", "k": k,
                     **{f"inner_kl_k_{value}": loss for value, loss in zip(K_GRID, inner_losses)}})
        train_answers = {arm: predictions[arm][train] for arm in ("P", "HP")}
        for arm in ("P", "HP"):
            # An outer-training row's globally cross-fitted B blend can have trained on
            # outer-test events. Refit this first stage entirely inside the outer train split.
            train_answers[f"{arm}→B"], _ = cross_fitted_blend(truth[train], train_answers[arm], base[train], inner)
        for arm, output in adjusted.items():
            train_p = train_answers[arm]
            have_train = np.isfinite(train_p)
            lam = fit_lambda(truth[train][have_train], train_p[have_train], train_priors[have_train])
            outer_p = predictions[arm]
            have_test = test & np.isfinite(outer_p)
            output[have_test] = blend_probability(outer_p[have_test], conditional[have_test], lam)
            fits.append({"fold": fold, "arm": arm, "prior": "class", "lambda": lam, "k": k})
    return {"class": conditional, **{f"{arm}→class": p for arm, p in adjusted.items()}}, levels, fits, tables


def grouped(rows, dev):
    events = np.array([row["event"] for row in rows])
    strata = np.array([row["stratum"] for row in rows])
    membership = np.isin(events, dev["events"])
    groups = {"all": np.ones(len(rows), dtype=bool), "dev": membership, "holdout": ~membership}
    groups.update({stratum: strata == stratum for stratum in STRATA})
    return events, groups


def interval_on(values, events, subset):
    use = subset & np.isfinite(values)
    return ci(values[use], events[use])


def gain_rows(contrasts, groups, losses, events, status):
    for group, subset in groups.items():
        for ref, arm in contrasts:
            delta = losses[ref] - losses[arm]
            available = subset & np.isfinite(delta)
            answer = arm.split("→")[0]
            fallback = int(np.count_nonzero(available & (status[answer] != "valid"))) if answer in status else ""
            yield {"group": group, "reference": ref, "arm": arm, **interval_on(delta, events, subset), "fallbacks": fallback}


def cluster_se_ratio(earlier, later, events):
    """Use ratio-of-sums cluster SEs and resample both targets' events together for the ratio CI."""
    _, inverse = np.unique(events, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.stack([np.bincount(inverse, weights=v) for v in (earlier, later)], axis=-1)

    def errors(pick):
        count = counts[pick][..., None]
        total = count.sum(axis=-2)
        score = sums[pick]
        residual = score - count * np.expand_dims(score.sum(axis=-2) / total, axis=-2)
        correction = len(counts) / (len(counts) - 1)
        return np.sqrt(correction * (residual**2).sum(axis=-2)) / total

    se_asof, se_t7 = errors(np.arange(len(counts)))
    draws = np.random.default_rng(BOOT_SEED).integers(len(counts), size=(N_BOOT, len(counts)))
    boot = errors(draws)
    low, high = np.quantile(boot[:, 0] / boot[:, 1], (0.025, 0.975))
    return {"se_as_of": se_asof, "se_t7": se_t7, "se_ratio": se_asof / se_t7, "ratio_lo": low, "ratio_hi": high}


def evaluate_q2(predictions, losses, y_asof, y_t7, events, groups):
    asof_loss = {arm: np.where(np.isfinite(y_asof) & np.isfinite(p), kl_vec(y_asof, p), np.nan)
                 for arm, p in predictions.items()}
    common_truth = np.isfinite(y_asof)
    means = [{"arm": arm, "target": target, **interval_on(table[arm], events, subset)}
             for arm in predictions for target, table, subset in (
                 ("t+7", losses, common_truth), ("as-of", asof_loss, common_truth), ("t+7 all", losses, groups["all"]))]
    contrasts = []
    for ref, arm in Q2_CONTRASTS:
        d_asof, d_t7 = asof_loss[ref] - asof_loss[arm], losses[ref] - losses[arm]
        common = np.isfinite(d_asof) & np.isfinite(d_t7)
        earlier, later, cluster = d_asof[common], d_t7[common], events[common]
        s_asof, s_t7 = ci(earlier, cluster), ci(later, cluster)
        contrasts.append({"reference": ref, "arm": arm, "n": s_asof["n"], "clusters": s_asof["clusters"],
                          **{f"as_of_{k}": s_asof[k] for k in ("mean", "lo", "hi")},
                          **{f"t7_{k}": s_t7[k] for k in ("mean", "lo", "hi")},
                          **cluster_se_ratio(earlier, later, cluster)})
    movement = [{"group": group, **interval_on(np.abs(y_t7 - y_asof), events, use)}
                for group, use in groups.items() if group not in ("dev", "holdout")]
    return means, contrasts, movement, asof_loss


def class_rows(tables, y, events):
    for fold, table in tables.items():
        for cell, fitted in sorted(table.items(), key=lambda item: (-len(item[1].task_indices), item[0])):
            index = list(fitted.task_indices)
            rate = ci(y[index], events[index])
            yield {"training_fold": fold, "level": LEVELS[3 - len(cell)], "cell": " | ".join(cell),
                   "tasks": len(index), "events": fitted.n_events, "rate": fitted.rate,
                   "rate_lo": rate["lo"], "rate_hi": rate["hi"], "eligible": fitted.n_events >= 3}


def type_audit(rows, dev, features, titles):
    review = read_csv(AUDIT)
    sample = random.Random(dev["seed"]).sample(dev["task_ids"], 60)
    if [item["task_id"] for item in review] != sample:
        raise ValueError("The hand-check rows differ from the seeded dev sample")
    positions = {row["task_id"]: i for i, row in enumerate(rows)}
    confusion = Counter()
    for item in review:
        i = positions[item["task_id"]]
        if (titles[i] != item["title"] or features[i].kind != item["final"]
                or any(item[name] not in MARKET_TYPES for name in ("initial", "manual", "final"))):
            raise ValueError(f"Hand-check title or classifier changed for {item['task_id']}")
        for version in ("initial", "final"):
            confusion[version, item["manual"], item[version]] += 1
    mismatches = {version: sum(n for (v, actual, pred), n in confusion.items() if v == version and actual != pred)
                  for version in ("initial", "final")}
    return [{"version": v, "manual": a, "classified": p, "tasks": n}
            for (v, a, p), n in sorted(confusion.items())], mismatches


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(row, name=""):
    if row[f"{name}mean"] is None:
        return "—"
    return f"{row[f'{name}mean']:.4f} [{row[f'{name}lo']:.4f}, {row[f'{name}hi']:.4f}]"


def md_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def gain_table(gains, group="all"):
    return md_table(("Reference", "Arm", "Group", "Tasks", "Events", "Fallbacks", "Gain [95% CI]"), (
        (r["reference"], r["arm"], r["group"], r["n"], r["clusters"], str(r["fallbacks"]) or "—", fmt(r))
        for r in gains if group is None or r["group"] == group
    ))


def target_table(contrasts):
    return md_table(("Arm vs B", "Tasks", "Events", "As-of gain [95% CI]", "t+7 gain [95% CI]", "SE ratio [95% CI]"), (
        (r["arm"], r["n"], r["clusters"], fmt(r, "as_of_"), fmt(r, "t7_"),
         f"{r['se_ratio']:.3f} [{r['ratio_lo']:.3f}, {r['ratio_hi']:.3f}]") for r in contrasts
    ))


def headline_summary(q1, q2, q3):
    overall = {(r["reference"], r["arm"]): r for r in q1 if r["group"] == "all"}
    p = overall["P→B", "P→V"]
    hp = overall["HP→B", "HP→V"]
    no_anchor = overall["P→B", "C→B"]
    class_gain = next(r for r in q3 if (r["group"], r["reference"], r["arm"]) == ("all", "B", "class"))
    ratios = [r["se_ratio"] for r in q2]
    return [
        f"Switching the blend prior from B to v1.2 changed gain by {fmt(p)} nats for Qwen P and {fmt(hp)} for Haiku HP.",
        f"After blending both arms toward B, the no-anchor C arm gained {fmt(no_anchor)} nats over the anchored P arm.",
        f"The five paired comparisons had as-of to seven-day standard-error ratios from {min(ratios):.2f} to {max(ratios):.2f}. Their intervals appear in Q2.",
        f"With close dates unknown, the conditional prior's gain over B was {fmt(class_gain)} nats.",
        "These are retrospective train-data diagnostics. The frozen NO-GO stands.",
    ]


def markdown(dev, q1, q2, q3, means, movement, fits, cells, mismatches, levels, hashes, db_hash):
    summary = "\n".join(f"- {line}" for line in headline_summary(q1, q2, q3))
    losses = {(r["arm"], r["target"]): r for r in means}
    loss_table = md_table(("Arm", "Paired tasks", "t+7 mean KL [95% CI]", "As-of mean KL [95% CI]"), (
        (arm, row["n"], fmt(losses[arm, "t+7"]), fmt(row)) for (arm, target), row in losses.items() if target == "as-of"
    ))
    movement_table = md_table(("Stratum", "Tasks", "Events", "Mean absolute price change [95% CI]"), (
        (r["group"], r["n"], r["clusters"], fmt(r)) for r in movement
    ))
    fits_table = md_table(("Arm", "Prior", "Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4"), (
        (arm, prior, *(row["k"] if arm == "class" else f"{row['lambda']:.2f}" for row in fits
                       if (row["arm"], row["prior"]) == (arm, prior)))
        for arm, prior in dict.fromkeys((row["arm"], row["prior"]) for row in fits)
    ))
    largest = [r for r in cells if r["training_fold"] == "all (descriptive)" and r["level"] == LEVELS[0]][:5]
    class_head = md_table(("Cell", "Tasks", "Events", "Training rate [95% CI]"), (
        (r["cell"], r["tasks"], r["events"], f"{r['rate']:.4f} [{r['rate_lo']:.4f}, {r['rate_hi']:.4f}]") for r in largest
    ))
    class_counts = Counter(levels)
    usage = ", ".join(f"{label} {class_counts[i]}" for i, label in enumerate(LEVELS))
    counts = dev["counts"]
    dev_strata = md_table(("Stratum", "Drawn events", "Dev tasks", "Holdout events by draw stratum", "Holdout tasks"), (
        (stratum, r["dev_draw_events"], r["dev_tasks"], r["holdout_draw_events"], r["holdout_tasks"])
        for stratum, r in dev["counts_by_stratum"].items()
    ))
    inputs = "\n".join(f"- `{name}` `{digest}`" for name, digest in sorted(hashes.items()))

    return f"""{SCOPE}

# Signal priors re-score

{summary}

All gains are in nats and equal the reference KL minus the arm KL. Point estimates weight tasks equally. The two-sided 95% percentile intervals resample whole events with {N_BOOT:,} draws and seed {BOOT_SEED}. The intervals hold the cross-fitted predictions fixed. Five event-grouped folds use seed {FOLD_SEED}. The scoring inputs are retrospective D-32 train tasks. The internal holdout is the prompt-development holdout inside that training data, and its events contribute to calibration for other folds. No prompts were tuned or run in this analysis.

The [frozen draw](../../eval/signal_test/prompt_dev_set.json), committed as `{DEV_COMMIT}`, selected {counts['dev_events']} events and {counts['dev_tasks']} tasks. The internal holdout has {counts['holdout_events']} events and {counts['holdout_tasks']} tasks. {counts['trace_viewer_events_in_dev']} of the {counts['trace_viewer_events']} trace-viewer events landed in dev. Event counts use the modal task stratum for the draw, with alphabetical ties. Task counts use each task's own stratum.

{dev_strata}

## Q1 — Blend toward the stratum rate or v1.2

B is the frozen stratum base rate and V is the recorded v1.2 clue forecast. B was originally estimated from training data that includes these tasks. Fit each blend on the other four event folds by minimizing mean t+7 KL. The grid runs from 0 to 1.50 by 0.01 in log odds. Grid ties choose the smaller lambda. Each arm's recorded fallback probability enters the blend as its original answer. A fallback contributes to the reported arm count. The Haiku arms share the frozen 464-task intersection across 116 events.

{gain_table(q1, None)}

The paired rows with P→B or HP→B as the reference measure the change from switching priors on the same answers. C→B versus P→B uses the same full-task intersection. The prompt arms also differ in their reasoning settings, so that comparison does not isolate the anchor's effect.

### Fitted lambdas and conditional prior k

{fits_table}

## Q2 — As-of and seven-day reconstruction

The scorer uses the last available quote at or before each cutoff, applying the task builder's midpoint rule and two-day staleness cap to both targets. {int(movement[0]['n'])} of {TASKS:,} tasks have both quotes. The tables below pair the targets on those tasks, and the seven-day-only means over each original arm's full coverage are in the CSV. Every blend retains its seven-day-fitted weight for the as-of diagnostic.

{loss_table}

{target_table(q2)}

SEs are event-clustered ratio-of-sums standard errors for the paired mean gain, with the usual finite-cluster correction. The ratio interval resamples the same events for both targets. Absolute price differences are in probability units.

{movement_table}

## Q3 — Conditional base rates

`pm.db` stores a single metadata snapshot per market and has no timestamped close-time history for these contracts. Every close-time feature is therefore unknown. This diagnostic uses the frozen benchmark's category, title and rules as listed-contract fields, with listing confirmed by a price at or before as-of. The snapshot cannot establish the edit history of those text fields. With the unknown band, the first lookup is effectively category × type, and the second lookup is effectively type. This run does not measure the incremental value of days to close.

The type review covered 60 tasks sampled from the prompt-dev list with seed {dev['seed']}. Initial disagreements were {mismatches['initial']}/60. The rules were revised once for next-officeholder fields, term-end deadlines, and calendar-bounded occurrences. The repeated comparison had {mismatches['final']}/60 disagreements on the same titles. The sample was used to revise the rule, so the final count describes that reviewed sample. The confusion matrix and titles are in the CSVs.

Each outer fold uses the other four folds' t+7 target-price mean per cell. Cells with fewer than three distinct events back off from category × days × type through type × days and type to B. With `e` events in the chosen cell, its weight is `e/(e+k)` and the remaining weight goes to the task's own frozen B. Inner five-fold event CV picks k from 2, 5, 10, and 20 within each outer training split. P→B→class and HP→B→class start with the B-shrunk answers, then cross-fit a second blend toward the conditional prior. P→class and HP→class start with the recorded answers. The Q1 lambda grid is used for each fit. Lambda training uses inner out-of-fold class priors and first-stage blends, and scoring uses outer held-out values. Outer-fold lookup counts were {usage}.

{gain_table(q3, None)}

The five largest most-specific cells by cohort task count are shown below. These all-cohort rates are descriptive. The fold-specific training rates and eligibility flags are in the class table CSV.

{class_head}

## Reproduction and integrity

Run `python -m scripts.signal_test.rescore_priors` from the signal worktree with its `src` on `PYTHONPATH`. The scorer refuses to overwrite artifacts. The [CSV directory](../../eval/signal_test/priors_rescore/) contains per-task values, fits, interval tables and the class audit. The read-only database SHA-256 matched before and after.

- `pm.db` `{db_hash.upper()}`
{inputs}
"""


def main():
    paths = {name: RESULTS / f"{name}.csv" for name in OUTPUT_FILES}
    for path in (*paths.values(), DOC):
        if path.exists():
            raise FileExistsError(path)
    before = check_db("before priors re-score")
    try:
        rows, dev, predictions, recorded_losses, status, hashes = load_frozen_rows()
        (y_asof, y_t7), features, titles = read_scorer_data(rows)
        hashes[AUDIT.name] = verify_hash(AUDIT, AUDIT_SHA256)
        confusion, mismatches = type_audit(rows, dev, features, titles)
        events, groups = grouped(rows, dev)
        folds = event_folds(events, k=N_FOLDS, seed=FOLD_SEED)
        for arm, p in predictions.items():
            available = np.isfinite(p)
            if not np.allclose(kl_vec(y_t7[available], p[available]), recorded_losses[arm][available], rtol=0, atol=1e-12):
                raise ValueError(f"Reconstructed t+7 losses disagree with recorded {arm} losses")

        q1_arms, fit_rows = [], []
        for arm in BLEND_ARMS:
            for prior in ("B", "V"):
                name = f"{arm}→{prior}"
                predictions[name], lambdas = cross_fitted_blend(y_t7, predictions[arm], predictions[prior], folds)
                q1_arms.append(name)
                fit_rows.extend({"fold": i, "arm": arm, "prior": prior, "lambda": lam, "k": ""}
                                for i, lam in enumerate(lambdas))

        class_preds, levels, class_fits, tables = fit_conditional(features, events, y_t7, predictions, folds)
        predictions.update(class_preds)
        fit_rows.extend(class_fits)
        tables["all (descriptive)"] = class_table(features, events, y_t7, np.arange(len(rows)))
        cells = list(class_rows(tables, y_t7, events))
        losses = {arm: kl_vec(y_t7, p) for arm, p in predictions.items()}
        q1_contrasts = ([(ref, arm) for arm in q1_arms for ref in ("B", "V")]
                        + [(f"{arm}→B", f"{arm}→V") for arm in BLEND_ARMS] + [("P→B", "C→B")])
        q1 = list(gain_rows(q1_contrasts, groups, losses, events, status))
        q3 = list(gain_rows([("B", "class")] + [(ref, arm) for arm in class_preds if arm != "class" for ref in ("B", "V")],
                            groups, losses, events, status))
        means, q2, movement, asof_loss = evaluate_q2(predictions, losses, y_asof, y_t7, events, groups)
    finally:
        after = check_db("after priors re-score")
    if before != after:
        raise ValueError("pm.db SHA-256 changed during re-scoring")

    def export(value):
        return value if np.isfinite(value) else ""

    per_task = [{
        **{key: row[key] for key in ("task_id", "target_id", "as_of", "event", "stratum")},
        "group": "dev" if groups["dev"][i] else "holdout", "fold": folds[i],
        "category": features[i].category, "days_band": features[i].days, "market_type": features[i].kind,
        "class_lookup": LEVELS[levels[i]], "truth_as_of": export(y_asof[i]), "truth_t7": y_t7[i],
        **{f"status_{a}": values[i] for a, values in status.items()},
        **{f"p_{a}": export(p[i]) for a, p in predictions.items()},
        **{f"kl_t7_{a}": export(loss[i]) for a, loss in losses.items()},
        **{f"kl_as_of_{a}": export(loss[i]) for a, loss in asof_loss.items()},
    } for i, row in enumerate(rows)]
    outputs = (q1, means, q2, movement, q3, fit_rows, cells, confusion, per_task)
    for path, result in zip(paths.values(), outputs, strict=True):
        write_csv(path, result)
    with DOC.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(markdown(dev, q1, q2, q3, means, movement, fit_rows, cells, mismatches, levels, hashes, after))
    print("\n".join(headline_summary(q1, q2, q3)))


if __name__ == "__main__":
    main()
