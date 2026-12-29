# The big comparison: the result (SMOKE, scored once on 25 December 2026)

**No clear difference.** By the rule fixed in `COMPARE_PLAN.md` before the first run, the new version (v0.4.10, the one that shows its reasoning step by step) is neither shown to be better nor shown to be worse than the old one (v0.3).
On average it can still be up to 0.058 worse, or up to 0.030 better (KL, 95% interval). That is not "they are equal".

The yardstick is the hidden Kalshi price of 23 December, not what happened in the world. So this says nothing about beating a market.

## The numbers
New minus old, question by question. **Above 0 means the new version was further from the price.** 95% intervals from 10,000 draws of whole groups of questions.

| Which pairs | Pairs | KL [95%] | Brier [95%] | New nearer on |
|---|---:|---:|---:|---:|
| **Main rule:** no question where either version saw odds | 32 (29 groups) | **+0.003 [-0.030, +0.058]** | +0.006 [-0.008, +0.031] | 18 of 32 |
| **Stricter rule:** no question with any flag | 25 | +0.006 [-0.037, +0.074] | +0.008 [-0.010, +0.039] | 15 of 25 |
| Described only: both passed their own checks | 28 | +0.003 [-0.035, +0.064] | +0.007 [-0.009, +0.035] | 17 of 28 |
| Described only: the new version's first judge alone | 32 | +0.010 [-0.024, +0.066] | +0.007 [-0.008, +0.033] | 17 of 32 |

The two rules agree. Average distance on the 32 pairs: old 0.061, new 0.064 (KL).

## What was run
- 42 Kalshi questions, frozen on 24 December. **41 pairs are finished, 409 of at most 420 calls were used.** The program stopped there by itself, because the last question (`KXAMZNGUIDCAPEXA-FY27-T285B`) no longer fitted under the cap.
- Every one of the 82 forecasts has a number. **Passed their own checks: old 37 of 41, new 41 of 41.**
- Flags: odds seen, old 5 and new 7; a number near the hidden price, old 7 and new 10.
- **Old answers that saw odds, by the wider scan `odds_seen.scan`: 6 of 41.** Five are among the flagged ones; the sixth (`KXGDP-27JUL29-T0.0`) was flagged for the new version, so this question was left out as well. *(Corrected on 27 December: this line said that it had stayed in. No number changes.)*
- **Models:** `sonnet` was asked for; every answer reports `claude-sonnet-5-6`. The tool itself (Claude Code 2.1.358) also used its small helper model `claude-haiku-5-5` in 267 of the calls. No answer was refused.

## What to know when reading this
1. **A known fault of the new version, found before the score.** Related markets are used one after another, and a later link can start from a price that ignores the earlier link. This version has it in all its answers. It is not repaired here; the size of its effect is unknown.
2. **Two of the 42 questions were also in the live run of 24 December** (`KXBLUESLIP-26-28JAN01`, `KXUSKRTARIFFRAISE-28-27APR01`). The live run works in its own folder with its own prices, and neither saw the other's answers.
   The plan has no rule for this, so both stay in. It was written down before the score.
3. **The run stood still from 00:23 to about 02:50 on 25 December.** After the five-hour limit had started again, the program kept reading the old usage figure. That figure was put aside (`usage_before_reset_dec25.json`) and the file emptied.
   No question, answer, count or line of code changed.
4. **One question weighs a lot.** On `KXHKRIDELOTTERY-28-27JUL01` (price 93.5%) the old version said 76% and the new one 34%. This was looked up after the score, so it explains the wide upper end and nothing more. The question stays in.
5. The new version may open web pages, the old one only searches. That is part of what was compared.

## What follows
- The new version stays the default, because it can be checked and argued with, **not because it is more accurate**.
- The earlier check on 6 questions (`A5_RESULT.md`: +0.072 [-0.046, +0.205]) leaned against the new version. This larger one hardly leans at all. The questions differ, so the two are not added together.
- The questions, prices and answers are spent. They are not scored again. A further comparison needs new questions (`REPEAT_PLAN.md` stands as it was).

Stored: `runs/harness/bench/compare-20261224/score.json` in the folder `priced-in-compare` (not in git).
