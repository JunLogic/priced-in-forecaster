# A5 result: v0.4.4 against v0.3 (SMOKE, scored once on 23 December 2026)

**Verdict by the rule fixed in `A5_PLAN.md`: no clear difference. But every average leans the same way: v0.4 a little further from the market.**
This check does not show that v0.4 is as good as v0.3. With so few questions, a real loss of moderate size would easily be missed.

- 15 of the 20 pairs were complete when the cap of 165 calls was reached (17 calls for v0.3, 148 for v0.4). The other 5 questions are left out of both versions, as planned.
- The yardstick is the hidden Kalshi price, not the outcome. Lower is better. Differences are v0.4 minus v0.3, so **above 0 means v0.4 was further away**. 95% intervals from a bootstrap over series.
- Valid forecasts among the 15: 12 for v0.3 and 12 for v0.4.

## Main numbers (every question with any leak flag left out: 6 questions remain)

| Comparison | KL [95%] | Brier [95%] | v0.4 closer on |
|---|---:|---:|---:|
| 1. v0.4 against v0.3 | +0.072 [-0.046, +0.205] | +0.046 [+0.002, +0.099] | 2 of 6 |
| 2. v0.4, first judge only, against v0.3 | +0.041 [-0.053, +0.139] | +0.032 [+0.001, +0.067] | 2 of 6 |
| 3. v0.4 against its own first judge | +0.031 [-0.005, +0.089] | +0.014 [-0.002, +0.042] | 2 of 6 |

KL is the main score and its interval holds 0, so the rule says "no clear difference". Brier disagrees: its whole interval is above 0 in comparisons 1 and 2. Six questions are too few to trust either interval.

## Second set, planned on 23 December before any score (only questions with an odds flag left out)

| Comparison | n | KL [95%] | Brier [95%] | v0.4 closer on |
|---|---:|---:|---:|---:|
| 1. v0.4 against v0.3 | 11 | +0.042 [-0.029, +0.121] | +0.026 [-0.000, +0.061] | 5 of 11 |
| 2. v0.4, first judge only, against v0.3 | 10 | +0.029 [-0.032, +0.091] | +0.019 [-0.001, +0.044] | 4 of 10 |
| 3. v0.4 against its own first judge | 10 | +0.010 [-0.023, +0.052] | +0.008 [-0.002, +0.025] | 4 of 10 |

The two sets agree on the verdict and on the direction. Asking the judge three times gave no gain in distance to the market; it was built for steadiness, and that is not measured here.

Questions with a flag, of 15: a number near the hidden price: 4 (v0.3) and 8 (v0.4); betting odds or a price: 2 and 3.

## What was seen that was not planned
The first run of `score_a5.py` filtered on a wrong field name, so its "second set" left nothing out (14 questions: KL +0.046 [-0.007, +0.113], Brier +0.022 [+0.003, +0.050]).
The main numbers were the same in both runs. The mistake was corrected and the planned set above was computed. The unplanned numbers point the same way.

## What the failures showed
- v0.4, 3 not valid. Two were a **false alarm in our own final check**: it did not know a start that lies halfway between two counts, and called the forecast invalid. Fixed after A5; both records now pass, and wrong halfway starts are still refused.
  One stopped itself because the hidden market was about to be shown to the model: the guard worked, but the user gets no forecast.
- v0.3, 3 not valid: twice a source date, once the hidden market.

## What follows
- v0.4 stays the default, because the fixed rule does not take that away, and because it is the version that explains itself. Nobody may say that it forecasts as well as v0.3, or better.
- This tested v0.4.4. The published pages of Li Qiang and Albanese, and the default, are now v0.4.5, which was not compared.
- A bigger comparison on new questions is needed. It costs about 10 calls a question.
