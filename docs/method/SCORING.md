# Method v0 leakage, scoring and calibration (phase M4)

Code: `src/implied/method/leak.py`, `scoring.py`, `h1.py`, `ablate.py`. Spec: `DESIGN_method_v0.md` (signals 1, 1b and 5,
scoring layers L2 and L3). Status: implemented and tested on synthetic runs and on a fixture bank through the M3 runner (fake
agent); no result yet. Scorer version: `score-v0.2`.

Set `PYTHONPATH=<worktree>\src` and use the venv's Python. `<batch>` = `runs/method/<batch>` (runner output), `<bank>` =
`runs/method/bank/<bank_id>`.

```
python -m implied.method leak-scan <batch> --targets <bank> --out <batch>/leaks.json
python -m implied.method score --mode hidden_price --records <batch>/records.jsonl --targets <bank> --leaks <batch>/leaks.json --out hidden.json --md hidden.md
python -m implied.method score --mode stale_anchor --records <batch>/records.jsonl --targets <bank> --leaks <batch>/leaks.json --out stale.json --md stale.md
python -m implied.method score --mode forecast --records <batch>/records.jsonl --targets <bank> --leaks <batch>/leaks.json --resolutions <resolutions.jsonl> --out forecast.json --md forecast.md
```

**A bank is checked before a label is read.** `leak-scan`, `score` and `h1 fit` run `check_bank` (`docs/method/BANK.md`: file
hashes, labels against the chain, leak and D-54 guards) on every `--targets` bank and stop with exit code 2 if it fails. A loose
`targets.jsonl` outside a bank folder is refused. The result stands in the report (`bank_checks`): read it, because "skipped" (no
chain, or the chain file not found) is not "passed". `python -m implied.method tasks check <bank> --chain FILE` checks a moved chain.

Exit codes: `leak-scan` 0 nothing flagged, 1 something flagged or not scannable; `score` 0 something was scored, 1 nothing
to score yet; 2 usage error for both.

## 1. Leak scan

Runs after the forecasts (it reads the targets). It flags, it never drops.

**Scanned:** the results of retrieval tools (WebSearch, WebFetch, `fetch_url`, shell or Python calls that use the network, and
files such calls saved), their URLs, the retrieval log, and the URLs the record cites. **Never scanned for numbers:** what the
agent wrote itself (assistant text, queries, the record, arithmetic in Python).

| class | fires when |
|---|---|
| `domain` | content from a denied host reached the agent: a fetch that worked, a market API called from the shell, or the record cites the host |
| `odds_pattern` | a probability-like number (63%, 63c, 0.63, 63-64%, 63/100, "sixty-three percent", +150 with a betting word, ...) within 12 words of an odds word and with 2 of the question's key terms within 25 words |
| `near_target` | such a number within 3c of the target or of a twin's price, next to 2 key terms or an odds word; or within 3c of a family member's price, next to an odds word |

Reported apart, not flags: `attempts` (a denied fetch, a refusal by the Kalshi tool), `listed_domains` (a denied site that is
only a link in a search result; `--strict-domains` makes it a flag), `suppressed` (a number in a quantity context such as "3%
inflation", or one of the question's own strikes).

`flag` by mode: hidden_price and stale_anchor, any class; forecast, only `domain` (a live market page is newer than as_of; quoted
odds are allowed because the price is on the task); no_market, never.

Report: `{leak_version, deny_list, rules, summary, records: [{record_id, task_id, mode, scanned, policy, flag, reasons, counts,
evidence: [{class, how, where, url, query, value, form, match, basis, near, key_terms, snippet}], attempts, listed_domains,
suppressed, near_prices_of, near_target_checked, key_terms, ...}]}`. `where` = `transcript.jsonl:<line>`.

**Limits.** A `near_target` hit with `basis: key_terms` can be chance: read the snippet. Odds written as phrases, images, and
numbers the model knows from training are invisible to it. The deny list is `config/denied_domains.json` (phase M3), with a
constant copy as fallback; the report names which was used.

### leak-v0.2 (method-fix2)

- One key term is enough for `odds_pattern` when a betting word or a market's name stands near the number (news gives the
  surname only: "Vance's odds of entering stand at 66%"); one key term within 3 words lets the target's and the twins' prices
  match ("Vance 73%"). False-positive tests: a share of the vote, a number next to another name, a weak odds word far away.
- Questions about a percentage (GDP, inflation, rates, polls, ...): a percent number needs a betting word, a market's name or
  "chance" next to it; otherwise it is the subject's own quantity, reported under `suppressed` as "percent question" (M4-S3).
- `near_target_by` counts near_target hits by whose price was matched (target, twin, family); `family_price_only` marks a
  record flagged only because of a family price, for a hand check.
- New class `self_reported` (the agent wrote a market price it should not have seen, kept by the runner) and `hand_check`
  (notes that mention a market or odds). The sanctioned kalshi-tool call is recognised only in its exact form.
- Each report carries the record's chain hash (`record_hash`) and `transcript_path`.

Not fixed (M4-S2 rows 2-5): bare numbers in a table, phrases ("coin flip", "two-in-three"), a market named more than 12 words
before the number, "66% of traders" read as a share of people. A `market_mentioned` class was not added.

## 2. Scores

### score-v0.3 (method-fix2)

- `--batches <batch folder ...>`: per arm and layer, `coverage` gives the tasks ASKED in the mode and the counts of no record
  (no record, runner error, refused as stale, unfinished), schema failure, L1 failure and scored rows, plus
  `with_missing_as_baseline`: the mean difference when every asked but unscored task counts as the headline baseline's own
  forecast (difference 0 there). Without `--batches` the report says that missing tasks are not counted. A batch with no
  record at all is listed under `batches_without_records` (M4-S1).
- `paired`: every two arms on the tasks both have in their primary slice, loss(A) - loss(B), mean / median / trimmed mean,
  cluster interval from 20 clusters. This is the comparison for "local within 0.03 nats of frontier".
- L1 is rechecked: `n_l1_fail`, and a slice `l1_pass_only` when the primary slice holds L1 failures (M4-N1). From score-v0.4
  (method-fix3, FX2-S1) the recheck reads each run's tool outputs from `--batches`, so it is the runner's L1 (base-rate
  count, tool match, research step); a record whose run folder is not in `--batches` gets no outputs (its counts fail).
  Without `--batches` counts are not compared, the slice is called `l1_pass_only_unverified`, and `l1_recheck` says so.
- score-v0.4, stale_anchor: `q_eq_anchor_rate` (share of rows with |q - anchor| <= 0.005) is printed next to KL in every
  slice (D-88.3): a KL close to the anchor baseline's may just mean the agent copied the anchor.
- A leak report is matched by the record's chain hash when both carry one; a report on another run of the same record_id
  counts as no scan (M4-S4).
- `as_of_lag_s`: median and maximum time from as_of to the run, per arm.

Difference = loss(agent) − loss(baseline) on the same records; **negative = the agent is better**.

| mode | target | loss | headline baseline | also |
|---|---|---|---|---|
| hidden_price | price at as_of | KL(crowd, agent) | `stratum_base_rate` | `uniform` (0.5), `own_base_rate` |
| stale_anchor | price at as_of | KL | `anchor` (price k days before) | `uniform`, `own_base_rate` |
| forecast, L2 | price at as_of + 7 d | KL | `no_change` (price at as_of) | `own_base_rate` |
| forecast, L3 | outcome | Brier, log loss | `market` (price at as_of) | `stratum_base_rate`, `own_base_rate` |

- The losses and the bootstrap are the live log's (`implied.live.score`): p is clipped to [0.01, 0.99] for KL and log loss
  (the report counts the clipped forecasts), 2,000 resamples of whole clusters, percentile interval.
- **Cluster** = the target's `cluster_id` (near-duplicate events share one), else its event. The ids hold within one bank; with
  targets of several banks in one call the clusters are worked out again over all of them (`twins.assign_clusters`), so the same
  question on two days is one unit. `clusters_from` says which rule was used. Score several days in ONE call for that reason.
- **`stratum_base_rate`**: the mean price of the other clusters' questions of the same mode, stratum and bank (for L3: the mean
  outcome of the resolved ones). It is the best constant the cohort allows, so a hard baseline, and the fair one: most prices in
  the pool are low, which makes 0.5 easy to beat. The report prints the pool's median and mean.
- **`own_base_rate`**: the record's p0, i.e. what the agent would have said without evidence.
- **Primary** = not flagged and completely scanned. `flagged`, `flagged:<class>`, `not_scanned`, `all` and (with several strata)
  `stratum:<s>` are separate slices.
- A 95% interval appears only from 20 clusters; below that the line says SMOKE and is not a result.
- **Every score is reported three ways, side by side (D-85.5): mean, median, 5%-trimmed mean**, for the agent, each baseline and
  the paired difference. The primary statistic is the mean; only it has the cluster-bootstrap interval. The trimmed mean leaves
  out floor(5% of n) records at EACH end, so below 20 records it equals the mean (`n_trimmed_each_end`). Trimming is by record,
  not by cluster.
- Why: one task can make most of a mean KL (in the first bank, one anchor move makes 97% of the stale_anchor baseline). The share
  of the largest record stands behind the three numbers; the JSON also has the mean without it. If mean and median disagree in
  sign, say so wherever the mean is quoted.
- A t+7 price is never used before its due time, even if a file already has one. Resolutions: JSONL lines `{task_id, kind:
  "price_t_plus_7" | "outcome", value, resolved_at}`, or `resolution` entries of a method chain with that payload.

Report: `{mode, now, clusters_from, arms: {<runner>/<model>: {<layer>: {target, primary_loss, headline_baseline, pool, primary,
slices, left_out: {pending, no_target, ...}, rows: [{record_id, task_id, event, cluster, y, q, q_raw, baselines, loss, flagged,
reasons, scan, clipped}]}}}, invalid_records}`.

## 3. H1 calibrator

`h1 fit --records R --targets T --mode M --leaks L --cutoff TS --out params.json`, then `h1 apply --records R2 --params
params.json --out R2h`. Form: `q = (1 - w) * expit(a + b * logit(q_raw)) + w * base_rate` (`arithmetic.apply_h1`).

- Only forecasts made before the cutoff whose label was also known by the cutoff; otherwise the fit refuses. `apply` refuses
  records from before the cutoff and records of another runner or model.
- a and b: ridge towards the identity; w: chosen on out-of-fold predictions (5 folds of whole clusters).
- Fewer than 30 records or 10 clusters: the identity, with the reason in the file.
- **Open decision (D-49):** our own forecasts are all from December 2026, and D-49 bars such data from training sets. Using a
  fitted H1 needs an explicit exception.

## 4. Ablation

`ablate spec --leaks L --record-id ID --tasks <bank> --out-dir D` writes the same task with a "Do not use <document>" line and
prints the rerun command for the M3 runner; it makes no model call. `ablate compare --spec D/spec.json --rerun <batch>` says whether
q moved towards or away from the leaked number, and is marked invalid if the rerun opened the blocked document anyway. The block is an
instruction, not a permission rule: the runner has no per-run deny option yet. One rerun is an example; use at least three.
