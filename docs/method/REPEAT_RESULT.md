# The second comparison: the result (SMOKE, scored once on 27 December 2026)

**No clear difference, again.** On 42 new questions the new version (v0.4.10, which shows its reasoning step by step) is neither shown to be better nor shown to be worse than the old one (v0.3). It could still be up to 0.027 worse, or up to 0.078 better (KL, 95% interval). That is not "they are equal".

The yardstick is the hidden Kalshi price of 26 December, not what happened in the world. So this says nothing about beating a market. The rules were fixed in `REPEAT_PLAN.md` before the first comparison was scored.

## In five sentences
1. We asked the old and the new forecaster the same 42 new questions, and again we could not show that one of them comes nearer to the market price than the other.
2. On the 37 questions that count, the new one was nearer 24 times, but the average gap (0.024, from 0.078 nearer to 0.027 further away) could be chance.
3. Both tests together, 69 questions, say the same: 0.011 nearer, from 0.045 nearer to 0.025 further away.
4. The new version stays the default for now. That is a choice, because its reasoning can be read and checked, and not a result of this test.
5. The market price is only a stand-in for the truth, and the plan allows no third run to settle this.

## The numbers of this run
New minus old, question by question. **Below 0 means the new version was nearer to the price.** 95% intervals from 10,000 draws of whole groups of questions.

| Which pairs | Pairs | KL [95%] | Brier [95%] | New nearer on |
|---|---:|---:|---:|---:|
| **Main rule:** no question where either version saw odds | 37 (36 groups) | **-0.024 [-0.078, +0.027]** | -0.006 [-0.025, +0.013] | 24 of 37 |
| **Stricter rule:** no question with any flag | 26 | -0.005 [-0.066, +0.057] | +0.005 [-0.010, +0.026] | 17 of 26 |
| Described only: both passed their own checks | 33 | -0.007 [-0.056, +0.043] | +0.003 [-0.009, +0.020] | 21 of 33 |
| Described only: the new version's first judge alone | 37 | -0.015 [-0.064, +0.033] | -0.003 [-0.020, +0.015] | 21 of 37 |

The two leak rules agree. Average distance on the 37 pairs: old 0.146, new 0.122 (KL).

## Both comparisons
| | Pairs | KL [95%] | Brier [95%] |
|---|---:|---:|---:|
| First (`compare-20261224`) | 32 | +0.003 [-0.030, +0.058] | +0.006 [-0.008, +0.031] |
| Second (this one) | 37 | -0.024 [-0.078, +0.027] | -0.006 [-0.025, +0.013] |
| **Together, a second reading** | 69 (61 groups) | **-0.011 [-0.045, +0.025]** | -0.000 [-0.014, +0.015] |
| Together, stricter rule | 51 (47 groups) | +0.000 [-0.041, +0.046] | +0.007 [-0.007, +0.025] |

By the plan's table, both intervals unclear means: **no clear difference; give the joint interval.** No third run.

## What was run
- 42 of 42 questions finished, 395 of at most 420 calls (394 left a transcript). The run ended by itself on Saturday 26 December at 17:19.
- Every forecast has a number. **Passed their own checks: old 38 of 42, new 42 of 42.**
- Flags: odds seen, old 2 and new 5; a number near the hidden price, old 3 and new 13. Five questions left the main result.
- **Same versions as the first run:** every answer reports `claude-sonnet-5-6`, through Claude Code 2.1.358. Claude Code also used its small helper model `claude-haiku-5-5` in 258 of the calls (267 in the first run). No refusal was found.

## Description only: the two known faults of the odds check
Counted by scanning all 394 stored transcripts twice, with the frozen check (v0.4.10) and with the repaired one (v0.4.12).
- **A web address read as "80%":** 0 of 42 questions.
- **A price one sentence after a market's name, missed:** 1 of 42, `KXTARIFFRATEPRC-27JAN01-7.5`, in the old version's answer. The number found there is a customs rate of 12.5%, so it is probably a false alarm of the repaired check. The question was already left out of the main result for other odds.
- So neither fault changes a number above.
- Old answers that the wider scan `odds_seen.scan` flags: 1 of 42 (`KXRIQUAHOG-27JUN30-T280000`), also already left out.

## What to know when reading this
1. **Overlap, written down before the score** (`COMPARE2_BEFORE.md`): 13 of the 42 questions are also in the 30B test, 18 of 42 count by event. None is in the live pulls of 20 and 24 December.
2. **A few questions weigh a lot.** The largest gaps for the new version are on `KXSPRLVLDATE-28JAN01-B271001` and `KXTRUMPMCENTEE-27DEC-27JUN`, the largest against it on `KXPRESCRYPTOBANHOUSE-26DEC-27JUL01` and `KXMAJORFEDLAW-28JAN01-AISAFE`. Looked up after the score; all stay in. On `KXTRUMPMCENTEE-27DEC-27JUN` the old answer had failed its own checks; on the 33 pairs where both passed, the gap is only -0.007.
3. Related markets are used one after another, and a later link can ignore an earlier one. This known fault of v0.4.10 was not repaired here; the size of its effect is unknown.
4. The markets are thin, and the new version is the middle of three answers against one single answer.

Stored: `runs/harness/bench/compare-repeat-20261226/score.json` in the folder `priced-in-compare2` (not in git); both together: `eval/method_v1/compare_repeat/both.json`.
