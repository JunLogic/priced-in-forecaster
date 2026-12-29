# A5: is the new harness worse than the old one?

Written on 23 December 2026, before any run. Status at the freeze: **bank and code frozen; nothing run, nothing scored.** Every result will be a SMOKE result (a small first check).

## The question
v0.4 was built to explain itself, not to be more accurate. It must not forecast clearly worse than v0.3. That is all A5 checks.

## The questions
- `eval/method_v1/a5/tasks.json`, SHA-256 `aba8ddec0e32b20fd607bc1d2815e656e1200ade98fbbb522af9448098d9809f`, frozen 2026-12-22T23:47:28Z.
- 20 Kalshi questions from the skill snapshot `20261222T173006Z`: 7 politics, 7 geopolitics, 6 economics. One per series, and never two on the same event. 19 of the 20 are thinly traded.
- Drawn in a seeded order by `harness-bench draw --topics`. Left out by code: everything that the live experiment holds (read with `git show`), the earlier banks, the demo
  forecasts, the track record (717 events, 347 series, 355 tickers) and the D-54 list.
- A first draw of 24 was discarded before any run: two of its questions were about the same Mexican election.
- Both arms use the same frozen snapshot. The question's own price is hidden from both.

## The arms
| arm | what | calls per question |
|---|---|---|
| old: `S+M` | harness-v0.3, one run, as it was shipped | 1 |
| new: `V4+M` | the current harness-v0.4 as it is shipped: plan, choose, up to two counts of past cases, three judge runs, and the middle of the three | 5 to 7 |

Both use Sonnet with live web search. Repairs come on top.

## How many questions
**All 20, with at most 165 calls for both arms together.** Changed on 23 December at 10:50, before any run and before anybody saw a score. The first version of this plan said 15
questions and 120 calls, because that was the budget then; the lead raised it, since the worklist asks for at least 20 questions.

The questions run in pairs: old, then new, then the next question, taking the topics in turn. So a stop leaves complete pairs. If the cap is reached, unfinished questions are left out of
both arms. If the account's own limit stops the run, the same command goes on later.
A run also stops, between two questions, once 85% of the account's five-hour or weekly allowance is used. A new-version answer with fewer than three judge runs is not kept; it is finished later.

## The score
- The target is the hidden market price, not the outcome. So A5 measures closeness to the market, which is not the same as being right. Prices of thin markets are noisy.
- KL (primary) and Brier (second) against that price; lower is better. Compared question by question; 95% interval from a bootstrap over series.
- Runs in which a source showed the hidden price are left out of the main numbers and reported apart.

| comparison | what it tells |
|---|---|
| 1. `V4+M` against `S+M` (primary) | what a user gets now against what a user got before |
| 2. `V4+M first judge` against `S+M` | the same with only the first judge run: better or worse reasoning, without the averaging |
| 3. `V4+M` against `V4+M first judge` | what asking three times adds |

Comparison 1 is unfair to the old version on purpose: three runs against one. Comparison 2 is there so that nobody mistakes averaging for better reasoning. (The two pooled counts are still
in comparison 2; they are part of the new design.)

## What the result will mean, fixed now
- **Clearly worse:** in comparison 1 the whole 95% interval of the KL difference (new minus old) is above 0, or v0.4 gives a valid forecast on at least 3 questions fewer than v0.3.
  Then v0.4 does not stay the default for numbers until the cause is found.
- **Clearly better:** the whole interval is below 0. Even then it is one small check, to be repeated on new questions before anybody repeats it as a fact.
- **Anything else:** "no clear difference on 20 questions". With so few questions a real difference of moderate size can easily be missed, and the report must say so.
- KL and Brier that disagree are both reported. No other score, subgroup or exclusion is added after the scores are seen.

## Rules
- The commit of the code is written here before the first run, and the code does not change until both arms are done.
- These questions are never used to tune the harness. The Aumann Room may use the same questions, but no A5 score may be computed before both arms are finished.
- A finished question is never run again. All runs, also failed ones, are kept.

## Commands
```
set IMPLIED_HARNESS_ROOT=E:\priced-in-pc\priced-in-explain\runs\harness
python -m implied.method harness-bench pairs --bank a5-20261223b --arms S+M V4+M --max-total 165 --lanes 2 --lane 0
python -m implied.method harness-bench pairs --bank a5-20261223b --arms S+M V4+M --max-total 165 --lanes 2 --lane 1
```
Only when both have finished: `python -m implied.method harness-bench score --bank a5-20261223b --out runs/harness/bench/a5-20261223b/score.json`.
Nobody looks at partial scores. Code commit at the start: `3d210dd` (frozen 23 December 2026, before the first run; harness-v0.4.4 with prompt judge-v8 against harness-v0.3).

## Added on 23 December 2026, 15:36, while the runs were going and before any score or partial result was read
Reason: the independent review (docs/reviews/REVIEW_skill_explain.md, S6) showed that one of the two leak flags, `near_target`, also fires on ordinary poll numbers close to the hidden price. The new version has 5 to 7 transcripts per
question and the old one has 1, so it would lose more questions for no good reason.
- **Unchanged:** the main numbers leave out every question with any flag, as planned above.
- **Added beside them:** the same three comparisons, leaving out only questions with an `odds_pattern` flag (a price or betting odds in a source), and the number of questions dropped in each arm for each flag. If the two sets of numbers disagree, the report says so.
- **Restarting:** the runs stopped at 11:28 (the account's limit). The frozen code then stopped twice more, because it re-read the old usage figure stored in a finished pair. Since 15:35 they are started by a small launcher outside `src`
  that counts a usage reading only while its window is running. Prompts, models and forecasts are untouched; the code is still `3d210dd`.
