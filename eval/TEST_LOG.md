# Test log

## V3 pre-registration

- Date: 28 November 2026 (Australia/Melbourne).
- Frozen commit: `064bda0c7d0217144e70baa861e81172285ab400` (`app-v1.0-rc`); prompts `app-v1.0`.
- Arm: no-LLM (the rules pipeline, BM25 top 30), seed 0. One execution.
- n: all eligible market-days at 00:00 UTC, 1–12 November 2026 inclusive, from the existing `pm.db`
  (`e13acdb2f0811bf4`). Use the V1 title filter, non-sports markets listed and open at as-of, quotes no
  older than one day and prices in [0.03, 0.97]. Purge events first listed before 1 November. Hide each
  task's target and near-duplicates. Apply the existing seeded 20% whole-event masking rule when siblings
  are available. Exhaustive enumeration has no per-event sampling cap.
- Metrics: BUILD.md §6 same-time reconstruction. Report KL loss and squared error, both with abstentions
  scored at nearest-market loss and on answered tasks. Report paired KL improvement versus nearest and
  heuristic with 95% percentile CIs (2,000 event-clustered bootstrap draws, seed 0), total and by type and
  stratum. Report coverage, input + model spread calibration and their event-clustered CIs, plus latency.
- Worked examples: three smallest absolute errors among answered tasks, then two largest absolute errors
  among answered tasks and the abstention with the largest nearest-baseline absolute error. Prefer distinct
  events within each group and break ties by task ID.
- Reason: first held-out look for v1.
- Publish the report from this run. Keep the frozen pipeline for these results.

```sh
IMPLIED_OFFLINE=1 IMPLIED_ALLOW_TEST=1 implied evaluate --split test --no-llm --n all --seed 0 \
  --start 2026-11-01 --end 2026-11-12 --reason "first held-out look for v1"
```

## Execution log

| date (UTC) | commit | model | prompt version | reason |
|---|---|---|---|---|
| 2026-11-28 12:12 | 064bda0 | none | app-v1.0 | first held-out look for v1 |

## v1.1 fresh-window pre-registration

- Registered 29 November 2026 (Australia/Melbourne). Frozen commit `fd5efb3583169ff768238e630ccc43bb24cb65e2` (`app-v1.1-rc`).
  Planner and range calibration v1.1, prompt version `app-v1.0` (unchanged). Use the branch after this
  documentation-only registration commit is pushed.
- Sealed snapshot `data/pm-20261129.db`, full SHA-256 `491fddfd82435011958419b7d3ba5572c1f251606f5496f44b84016cf66dc5e7`. Evaluation as-of times are
  00:00 UTC each day **13–27 November 2026 inclusive**. The refresh includes 28 November observations
  available at acquisition. Dev was September–October. **Dev2 is the burned 1–12 November window** from
  the original v1.0 held-out run. Fitted the fixed ±16.60 pp widening on dev only.
- Exhaustively enumerate eligible non-sports, open and listed market-days with a V1-filtered title,
  an as-of quote no older than one day and price in [0.03, 0.97]. Mask the target and near-duplicates.
  Apply the V3 20% whole-event masking rule for available siblings, with one seeded pass in date and
  market-ID order. No per-event sampling cap. The unit is the as-of market-day, which can carry a prior
  day's quote within the freshness limit.
- Report cohorts separately. **New events** first listed on or after 13 November per the strict D-22
  rule. **Continuing events, unseen dates** first listed before 13 November, a temporal holdout only.
  First listing is the earliest guarded historical market listing for the event in the sealed snapshot.
- Both arms run in one invocation on identical tasks, no LLM, BM25 top 30, seed 0.
  **Calculator-only** disables the heuristic fallback. **Calculator+fallback** runs the labelled
  validated fallback on calculator abstentions. The comparison heuristic uses evaluator-known event
  grouping, while the fallback derives relationships from the question and visible hits.
- Metrics follow BUILD.md §6 and V3. Report same-time KL and squared error, with abstentions scored
  at nearest-market loss, and on each arm’s answered tasks. Report paired KL improvement against
  nearest and heuristic, coverage, hidden price inside the displayed range, selected families,
  execution errors and latency (median, p90 and maximum). Use 2,000 seed-0 paired, event-clustered
  percentile bootstrap draws for 95% CIs. Report type and structural-stratum breakouts for each cohort
  and arm. Paired answered improvement uses tasks answered by both systems in the pair.
- Worked examples per cohort use calculator+fallback absolute error. Pick the five lowest among
  answered tasks and four highest among answered tasks plus the worst abstention by nearest-market
  absolute error, or five highest answered if all tasks have estimates. Prefer distinct events among
  answered examples, with task ID breaking ties. Show both arms for each example.
- Reason is the first and only fresh-window evaluation for v1.1. Publish the result as observed in
  `RESULTS_v1.1.md`. The v1.0 comparison uses dev and the burned dev2 window only.

```sh
IMPLIED_OFFLINE=1 IMPLIED_ALLOW_TEST=1 implied evaluate --split fresh --db data/pm-20261129.db \
  --n all --no-llm --seed 0 --both-arms \
  --sha256 491fddfd82435011958419b7d3ba5572c1f251606f5496f44b84016cf66dc5e7 \
  --reason "v1.1 fresh-window execution"
```

### v1.1 execution log

| date (UTC) | commit | model | prompt version | reason |
|---|---|---|---|---|
| 2026-11-28 14:54 | 0737252 | none | app-v1.0 | v1.1 fresh-window execution |

## train-v1 G1/G2 results

Pre-registration `docs/build/G1G2_PREREG.md` (FINAL, commit `18264d4`, SHA-256
`c69881f7b6a10479fc4891a70197ecc4b8a1c35743772d40569e49baad02eaf2`). The invocation rows are in the execution log
below, which stays the last section of this file.

- **G1 (2026-11-29 14:06 UTC, one look): FAIL.**
  - SFT adapter `49f2fd2d…6233` on all 800 dev tasks.
  - Valid-spec 98.5% (pass).
  - KL improvement vs the heuristic -0.064 [-0.114, -0.020]: the lower bound is not above −0.02, so this fails.
  - vs nearest +0.118 [+0.046, +0.195].
  - Full breakdown: `eval/results/train-v1-G1-dev.md`.
  - Invocation:

    ```powershell
    python scripts/train_v1/g1g2.py score --split dev --allow-dev --gate G1 --reason "G1 dev look, step 6, pre-reg 18264d4" `
      --expect-adapter-sha256 49f2fd2d56bb66004a5a8406ad217454bd3326f6c53368299a5095d393c46233 --db pm.db `
      --model-path <Qwen3-1.7B snapshot 70d244cc> --adapter runs/g1g2/sft --out runs/g1g2/score_dev_sft_G1
    ```
- **G2 (2026-11-30 00:54 UTC, one look): FAIL.**
  - GRPO final adapter `dd7ae0c2…e9b0` (200 steps, not aborted) on all 800 dev tasks, paired with the G1 SFT records.
  - GRPO − SFT -0.078 [-0.163, +0.001]: the lower bound is not above 0, so this fails.
  - Valid-spec 98.8%.
  - Secondary: vs the heuristic -0.142 [-0.222, -0.071]; vs nearest +0.041 [-0.016, +0.095].
  - Full breakdown: `eval/results/train-v1-G2-dev.md`.

## train-v1 G1/G2 dev execution log

| date (UTC) | commit | gate | model | adapter | prompt version | dev tasks SHA-256 (16) | n | reason |
|---|---|---|---|---|---|---|---|---|
| 2026-11-29 14:06 | 18264d4 | G1 | Qwen3-1.7B | sft 49f2fd2d56bb | forecaster-v0.2 | 04160cf8d9d6e7bb | 800 | G1 dev look, step 6, pre-reg 18264d4 |
| 2026-11-30 00:54 | befaa95 | G2 | Qwen3-1.7B | final dd7ae0c2f661 | forecaster-v0.2 | 04160cf8d9d6e7bb | 800 | G2 dev look, step 7, pre-reg 18264d4 |

## G3 pre-registration: stage-1 text freeze (registration record, not an execution row)

- Frozen text: `docs/build/G3_PREREG_DRAFT.md`, "FINAL — STAGE 1 (text)". Branch `g3-prereg`.
- Stage-1 commit: `8c3cb7d2bf4f1fa50c41d4f91fbfe301d5c5fc1c`, pushed to `origin`.
- SHA-256 of the file at that commit: `be82d4d0c2a66027e495ad8b982f35f34125b51960d58958f54f9a5e8d78a3a5`.
- Time (UTC, commit time): 2026-12-05T23:32:45Z (6 December 2026, Australia/Melbourne).
- Stage 2 (code): pending. December snapshot: not pulled. G3 execution rows: none.
- No second collaborator read recorded at this freeze. Nothing from the December window was read in making it.

## G3 pre-registration: Amendment 1, stage 1 (registration record, not an execution row)

- Amendment 1 appended to `docs/build/G3_PREREG_DRAFT.md`, before any December data (D-62; scope entry renumbered D-61).
- Amendment 1 commit: `7acd4496108c6d5aa5b4e32cf8285f1f2c8262c5`, pushed to `origin/g3-prereg`.
- SHA-256 of the file at that commit (reference copy for the guards): `f91f0062cd77c260def588869fcdefdfb77b40bf04e614d5efaa7cdf46268e79`.
- Time (UTC, commit time): 2026-12-05T23:46:57Z (6 December 2026, Australia/Melbourne).
- Stage 2 (code): pending. D-49's December bar is not lifted. G3 execution rows: none.

## G3 pre-registration: stage-2 code freeze (registration record, not an execution row)

- Stage-2 commit: `a19c9abb5c24d5e568d916924995790dbd9cd718`, pushed to `origin/g3-prereg` (D-66 records the stage-2 decisions; D-65 recorded with it).
- Time (UTC, commit time): 2026-12-06T08:12:21Z (6 December 2026, Australia/Melbourne).
- Test summary at the stage-2 code (3 usual deselections; GPU hidden, HF offline): 393 passed, 1 skipped, 3 deselected in 177.33s (0:02:57).
- pm.db SHA-256 before and after: `1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5`. No pm-2027-01.db exists.
- Per A1.5 the December bar lifts at this pushed commit for Polymarket via the frozen pull script only, on or after 2027-01-04T00:00Z; Kalshi December data stays barred (D-49).
- Second collaborator read: not done (disclosed per §11). G3 December snapshot: not pulled. G3 execution rows: none.
