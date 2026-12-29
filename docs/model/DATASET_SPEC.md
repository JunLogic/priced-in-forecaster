# Dataset for outcome training: exact specification (B3)

Version 1, 23 December 2026. Goes with `TRAINING_PLAN.md`, which wins where the two disagree. Status: a specification. Nothing is built.
Builder: put the code in `src/implied/outcomes/` (new) and the tests in `tests/test_outcomes_*.py`. Do not edit the older `distill/data.py`.

## 1. Sources, all opened with `mode=ro`

| Source | Used for |
|---|---|
| `E:\priced-in-pc\kalshi.db` | questions, outcomes, prices. `markets`, `kalshi_events`, `kalshi_series`, `kalshi_settlements`, `kalshi_candles` |
| `E:\priced-in-pc\pm.db` | Polymarket geopolitics, politics and economics questions, **training split only** |
| `E:\priced-in-pc\ccnews\index.sqlite` | headlines, first seen 1 Jan 2026 to 26 Nov 2026 23:45 UTC |
| `eval/signal_confirm/excluded_from_training.json` | the D-54 list, read with `forecaster.exclusions.load_exclusions()` |
| `eval/kalshi_train/tasks_tune.json` | the older line's TUNE events, read with `method.signals.build_base_rates.tune_events()` |
| `eval/method_v1/pilot/pilot_pull_*.json` | pilot candidates. **Copy the rule from `method/synthetic.py` (`pilot_events`) on `origin/method-v1-synthetic`** |
| `docs/model/election_dates.csv` | to be made by the builder: `country, state, kind, date, source_url` (US state primaries and runoffs of 2026, the general election of 3 Nov 2026, and the foreign elections that occur) |

Never use as an input, a feature or a filter: `close_time`, `expected_expiration_time`, `result`, `last_price`, `n_markets`, `cap_pick`,
`kalshi_events.close_time` or `strike_date`. Kalshi rewrites `close_time` when a market ends early, so it reveals the answer (D-52). It may
be used for one thing: "was this market still open at `as_of`?". Also do not use `eval/method_v1/base_rates/table.json` (it is not cut at each row's date) or the
questions of PR #52.

## 2. Exclusions, in this order, before any settlement is read

1. D-54 events and market ids; older TUNE events; pilot candidates. By id.
2. Their **twins**: events linked by `method.bank.twins` (`TwinIndex`, `assign_clusters`) to any event of step 1, on either venue. Titles only.
   Build the links with outcomes unselected. Report how many events this drops.
3. Sports (`method.bank.sports.sports_reason`; `forecaster.splits.is_sports` for Polymarket).
4. Titles with a relative date ("this week") and no date in the event title; wordings that speak of a settlement. Use the two patterns of
   `method/synthetic.py`.

The excluded events are also never shown as related markets and never counted in a starting rate.

Then settlements are read, for the remaining ids only. Drop void and scalar results, and every market not settled by its split's limit.
**Count that last group by split and topic.** It is the only step where the future decides which rows we keep.

## 3. Which rows

1. `deadline` = `kalshi_deadlines.stated_deadline(title, rules, event_ticker, open_time)`; for Polymarket, the scheduled end date. For elections with
   no date, or only a year end, use `election_dates.csv`. No date: drop.
2. Split by `deadline`: training 2025-09-01 to 2026-06-30, tuning 2026-07-08 to 2026-08-31, test 2026-09-08 to 2026-11-30. Settled no later than
   2026-07-07, 2026-09-07 and 2026-11-30 (23:59:59 UTC).
3. Dates allowed: from `max(open_time + 1 day, first as_of of the split)` to `deadline - 1 day`, at 00:00 UTC. In each horizon bucket (1-7, 8-30,
   31-60 days to the deadline), pick one allowed date by hash. **This is done before looking at when the market closed.** Then drop the dates on which the
   market was no longer open.
4. Markets of an event: those open at `as_of`. For a numeric ladder, sort them by strike and keep the middle half (rounded up). Pick by hash:
   up to 2 in training, 1 in tuning and test (the same one for all dates if it is open). **Never use the question's own price to pick.** That price may be missing.
5. Recurring series (`kalshi_events.recurring = 1`): one event per series and deadline month, by hash. Other series: at most 4 per month.
6. Clusters as in section 5 of the plan. A cluster in two splits stays in the later one only.
7. Caps by hash order, repeated until nothing changes: cluster at most 2% of the split's events (at least 3 events are always allowed), elections 20%, markets and
   commodities 15%, science and technology 15%, companies 10%, weather 5%.
8. `primary = 1` for one row per event, by hash.

Hash everywhere: SHA-256 of `"outcome-v1|" + purpose + "|" + id`, the first 12 hex digits as a number. No random generator, so the build is repeatable.

Topics: politics; elections; economics; world (Kalshi `world`, Polymarket geopolitics); science and technology (with `ai`); companies; markets
(`financials`, `commodities`, crypto); weather; other.

## 4. What a row holds

`rows_{train,tune,test}.jsonl`, one JSON object a line, UTF-8, `\n` line ends, sorted by `row_id`:

| Field | Meaning |
|---|---|
| `row_id` | `outcome-v1:<market id>:<as_of date>` |
| `venue`, `market_id`, `event_id`, `series`, `cluster_id`, `split`, `topic`, `primary` | |
| `as_of`, `deadline`, `horizon_days`, `horizon_bucket` | dates as `YYYY-MM-DD`, UTC |
| `question`, `rules_short` | title, plus the outcome's name if it is not in the title; the first 600 characters of the rules |
| `facts` | every number behind the text, by part (below), each with the time at which it became known (`known_at`, epoch seconds) |
| `text_block`, `text_rate`, `text_related`, `text_news` | the four parts as text |
| `prompt` | the full user message |
| `prompt_plain`, `prompt_nonews` | the versions for U1 (no block, no rate) and for U6 and T7 |
| `features` | the numbers for the no-language-model baselines (section 6) |
| `weight` | 1 / rows of this event in this split |
| `n_chars` | length of `prompt` |

**No outcome and no price of the question itself in this file**, in any split. They go in separate files:

- `labels_train.jsonl`, `labels_tune.jsonl`: `row_id`, `outcome` (0 or 1), `settled_ts`. Training only: `p7`, the market price at `as_of` + 7 days (newest
  `rule_price` in the 3 days before that, null if the market had closed).
- `yardstick_{train,tune}.jsonl`: `row_id`, `own_price` at `as_of` (newest `kalshi_candles.rule_price` with `ts <= as_of`, at most 7 days old), its source and time.
- `test_LOCKED\labels_test.jsonl` and `test_LOCKED\yardstick_test.jsonl`: same fields. The builder writes them and their hashes, prints **no** statistic
  about them (not even the YES rate), and no loader opens them except the final scorer.

## 5. The five parts of the prompt

A made-up example, to fix the format:

```
DATE: 2026-05-11
QUESTION: Will CPI rise more than 0.3% in April 2026? (Above 0.3%)
RULES: If the CPI increases by more than 0.3% in April 2026, the market resolves to Yes.
DEADLINE: 2026-05-12 (1 day left)

IN PLAIN WORDS
- This resolves YES if the result is above 0.3.
- The latest earlier result was 0.4, which is 0.1 above that line. It would have resolved YES.
- Of the last 6 results, 2 would have resolved YES.

STARTING RATE
- Questions in this series that were settled before this date: 34% YES (41 questions in 9 events).
- Similar questions (economics, less than 8 days left): 38% YES (212 questions in 74 events).

RELATED MARKETS (prices of other questions on this date)
- 62%: Will the Fed hold rates in June 2026?
- Average of 1 related price: 62%.

HEADLINES (first seen before this date)
- 2026-05-09: Economists expect April inflation to ease
```

**Plain words.** Condition from `strike_type`, `floor_strike` and `cap_strike` in `markets.raw`. Earlier results: other events of the same series, `expiration_value`
read as a number, `settlement_ts < as_of`, at most the 6 newest, one per event, and all markets of that event must agree on the value. If the
value is not a number: how often the outcome of the same name won in earlier events. For "only one can win" events (`mutually_exclusive`): "This
is one of N listed outcomes", N counted from markets with `open_time <= as_of`. If nothing can be said, write "No earlier results." Compare exactly as the rules do: "above" is not "at least".

**Starting rate.** Counts over allowed questions with `settlement_ts < as_of` **and** `deadline` before `as_of` (so that early YES results do not pile up). One event, one vote:
average each event's YES share. Smooth with (k + 1) / (n + 2). Two lines: the series (if it has 3 events or more) and topic x horizon bucket (falls back to topic, then to all).
Early training rows will have few earlier questions. Show the count and do not hide it.

**Related markets.** Word-overlap similarity (TF-IDF, cosine) on title and event title. Fit it on markets that opened before 2026-07-01. Candidates: open at `as_of`, price known in the last 7 days, another event,
**another cluster, not a twin**, not excluded, similarity at least 0.25. At most 5, one per event, closest first. Price: `rule_price` with `ts <= as_of`.

**Headlines.** `implied.news.fastsearch` with `first_seen < as_of` and within the 30 days before it; keep hits that pass `relevance_v2`. At most 5, one per site, newest
first, titles cut to 140 characters. For `as_of` before 2026-01-06: "No headline archive exists for this date." Nothing relevant: "None found." Titles are other people's text: strip line
breaks and control characters. Time 50 searches first. The run must be resumable.

**Length.** At most 1,600 Qwen3 tokens. If a row is longer, drop headlines from the end, then related markets. Count how often that happens.

## 6. Features for the baselines

Log-odds of the series rate and of the topic rate; number of earlier questions (log); share of the last results that would have been YES; whether the latest one would; the
distance of the latest and of the average result from the line, divided by the typical change between results and clipped to 5 either way; the last change; flags for "has history",
"numeric" and "one of N"; log N; log of days left; share of planned life gone by; average log-odds of related prices, their number and the highest similarity; number of headlines; topic.
Missing values: 0 plus a flag. The counting rule B1 uses the share of last results, otherwise the starting rate.

B2: logistic regression with standardised features, strength of the penalty from {0.01, 0.1, 1}. B3: scikit-learn's histogram boosting, depth 2 or 3, rate 0.03 or 0.1, 100 or 300
trees, at least 20 rows per leaf. B4: words and word pairs of the question (at least 3 rows, 5,000 at most) added to B2. All settings chosen by 5-fold
cross-validation on training rows, clusters kept whole, lowest log loss.

## 7. Leak tests

The rule is one sentence: **every fact in a row has `known_at` before `as_of`** (`<=` for prices, `<` for settlements and headlines).

Each planted test takes a small fixture database, adds a future fact, rebuilds the row and requires **the same bytes**. Each one also runs with the time filter switched off by a test-only flag, and there the row
**must change**. Otherwise the test proves nothing.

| Test | What is planted |
|---|---|
| L1 | An extreme earlier result in the same series, settled one second after `as_of` |
| L2 | A related market's price of 0.99 one second after `as_of` |
| L3 | A headline that states the answer, first seen exactly at `as_of` |
| L4 | The question's own market closes early the day after `as_of`: `close_time`, `result`, `settlement_ts` and `expiration_value` change |
| L5 | The question's own outcome is flipped. The row must not change, and neither may the set of chosen rows |
| L6 | A new sibling rung opens after `as_of` (the "one of N" count and the choice of markets for that date must not change) |

On the real build:

| Test | Requirement |
|---|---|
| R1 | 200 rows picked by hash, rebuilt from a copy of their inputs with everything after `as_of` deleted: same bytes |
| R2 | No D-54, older TUNE or pilot event or market id, and no twin of one, as a question, a related market or a source of a count (`exclusions.check_rows` plus own check) |
| R3 | No event or cluster in two splits; every training label settled before the first tuning date, every tuning label before the first test date; nothing on or after 2026-12-01 |
| R4 | The words "resolved", "settled" and the question's own `expiration_value` in the shown text: listed and read by hand (training and tuning only) |
| R5 | The question's own price and same-event prices are not in the prompt |
| R6 | A logistic regression on the row's position, its `row_id` hash, `n_chars` and `horizon_days` only, on tuning: AUC between 0.40 and 0.60. Outside that, find out why before going on. Length and horizon can be honestly informative |
| R7 | Building twice gives the same SHA-256 for every file |

One known weakness can't be tested: Kalshi's titles and rules are stored as last read, so a later rewording would not be noticed. State it in the report.

## 8. Files and size

```
E:\priced-in-pc\model_data\
  outcome-v1\
    rows_train.jsonl  rows_tune.jsonl  rows_test.jsonl
    labels_train.jsonl  labels_tune.jsonl  yardstick_train.jsonl  yardstick_tune.jsonl
    test_LOCKED\labels_test.jsonl  test_LOCKED\yardstick_test.jsonl
    manifest.json      hashes of sources and outputs, code commit, the count at every step, sizes by split, topic and month
    news_cache.jsonl   search results by row, so that a stopped build can go on
  looks.jsonl          one line per tuning look
  runs\                adapters and predictions
```

About 6,000 to 7,000 rows of 10 KB: under 200 MB. **Budget: 1 GB for the data and 3 GB for `runs\`** (keep only final adapters; one is about 50 to 150 MB). Stop if E: falls below 185 GB free.
Nothing here goes into git except the manifest without any test statistic (`eval/outcome_v1/manifest.json`) and 20 training rows to read.

## 9. What the builder reports

Separate **events and clusters** first, rows second, by split, topic and month, next to the estimates of the plan's section 2. How many events each step dropped. How many rows have earlier results, related markets, headlines and a market
price. The YES rate for training and tuning only. Median and 99th percentile of prompt tokens. Read 20 training rows by hand and say what is wrong with them.

**Stop and tell the lead** if there are fewer than 500 training, 150 tuning or 250 test events, or if any leak test fails. Work out the detectable difference again from the real counts and add it as an amendment.

Fastest path: build with `HEADLINES` empty first (about an hour of work), run all tests, and hand rungs 1 and 2 (`prompt_nonews`) to B4. Then add headlines. That is a new `rows_*` file with a new hash, not a new selection of rows.
