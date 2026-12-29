# The 30B test: the early result (scored once on 27 December 2026)

**Not promoted. Spending on the local model as a forecaster pauses. It may still write explanations.** That is what the plan says for this result (`LOCAL30B_PLAN.md`, carried over by `LOCAL30B_PLAN_v2.md`). With the model the forecast came a little nearer to the market price than the formula alone, but less than half as much as the plan asked for.

The yardstick is a market price, not the outcome. The outcome look follows once, from 5 April 2027.

## In five sentences
1. The local 30B model read evidence on 80 open questions and corrected a simple formula, and it missed the bar we had set.
2. The corrected forecast was 0.024 nearer to the market price (95% interval: 0.002 to 0.054 nearer), and we had asked for at least 0.05.
3. The model hardly ever moved: it called 450 of 480 pieces of evidence "no effect" and changed 15 of 80 forecasts, and two questions make up about four fifths of the gain.
4. The formula is a weak opponent here, because only 2 of the 80 questions had an earlier, settled question of the same kind to go by, so even this small gain says little.
5. By your plan, spending on it as a forecaster now pauses; this does not prove that local models cannot do it.

## The numbers
Below 0 means nearer to the price than the formula. 95% intervals from draws of whole groups (80 questions, 77 groups).

| | Asked for | Found |
|---|---|---|
| Formula + 30B minus formula, KL | -0.05 or lower | **-0.024 [-0.054, -0.002]: missed** |
| Whole interval below 0 | yes | yes, just |
| Forecasts through all checks | 72 of 80 | 80 of 80 (2 of them with an empty packet) |

Brier, description only: -0.007 [-0.016, -0.000]. Average distance (KL): formula 0.274, with the 30B 0.251 (rounded; the exact gap is 0.0236).
Topics: politics 49, economics 23, geopolitics 8 questions.

## Description only, decides nothing
- **With a headline / without:** -0.054 [-0.129, -0.001] on 30 questions, -0.005 [-0.019, +0.004] on 50. We did not test whether the two differ.
- **Another question's evidence:** the model called all 480 pieces "no effect" and changed no forecast. This fits the idea that it notices what a text is about, but it is weak evidence: it also called most of its own evidence "no effect".
- **Its own evidence:** 450 "no effect", 19 towards No, 11 towards Yes. Of the 15 forecasts it changed, 12 came nearer to the price and 3 went further away.
- **Few questions carry it:** `KXHASCRM-27-TKEL` and `KXDSCCCHAIR-27FEB01-KGIL` make up 79% of the net gain. Looked up after the score.
- No second try and no fallback was needed. A question took 1.3 minutes (median).
- No sign of the hidden price was found in a packet.

## What must stand beside it
- **The formula is a weak opponent here:** 2 of 80 questions have an earlier result, and 46 of 80 run longer than it was fitted for.
- Only 30 of 80 packets hold a headline.
- A market price of a thin market is not the truth.
- 13 of the 80 are also in the second comparison of the forecasters; none is in the live pulls of 20 and 24 December.
- A miss does not prove that local models cannot do it.

Stored: `eval/local30b/run-20261226/EARLY.json` and `report.html`. The hidden prices are not in git.
