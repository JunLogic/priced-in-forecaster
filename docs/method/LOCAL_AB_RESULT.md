# Result: the small local model with the old and the new forecaster

Scored once, on 24 December 2026 at 09:50, by [LOCAL_AB_PLAN.md](LOCAL_AB_PLAN.md), which was fixed before the first run. **SMOKE:** 36 questions, one run each, distance to a hidden market price and not to what happened. All 108 runs gave a number.
Numbers: `eval/method_v1/local_ab/score.json`. Lower is better; intervals are 95%, drawn over whole clusters.

| Version | KL | Brier | passed its own checks | used an item and copied 0.3 with 0.5 |
|---|---:|---:|---:|---:|
| `v03` (one step) | 0.202 | 0.085 | 31 of 36 | 0 of 36 |
| `v046` (up to three steps) | 0.304 | 0.129 | 14 of 36 | 5 of 20 |
| `v047` (the same, repaired) | 0.361 | 0.131 | 19 of 36 | 0 of 25 |

**Main comparison, v047 minus v046: no clear difference.** KL +0.058 [-0.077, +0.206], Brier +0.003 [-0.047, +0.052]. The second condition for "it hurt" is not met either: v0.4.7 gives more valid forecasts, not fewer. The repair cured the copying. We cannot say
that it made the forecasts better or worse.

**Described, not claimed (the plan's second part).** Both new versions were further from the price than v0.3: v046 minus v03 KL +0.102 [+0.005, +0.199]; v047 minus v03 KL +0.160 [+0.012, +0.327]. The Brier intervals reach just below 0 (+0.044 [-0.000, +0.088] and
+0.046 [-0.007, +0.108]). Where both versions passed their checks the sign turns (v046: 12 pairs, -0.058 [-0.236, +0.120]; v047: 16 pairs, -0.041 [-0.165, +0.132]), but these are few pairs, chosen by the result of the checks.

## What it means
- **With this small model the old one-step version is the better choice for a number.** The new one breaks a question into steps, and the small model fills them badly: about half of its forecasts failed our checks, mostly because they broke limits set by neighbouring
  markets or did not keep to the answer format. In 16 (v0.4.6) and 11 (v0.4.7) of 36 answers it used no evidence at all.
- **It says nothing about Claude.** Sonnet was compared in A5 (15 pairs, no clear difference on KL). The frozen comparison with 42 questions (`COMPARE_PLAN.md`) is the test for that. This result is a reason to expect less from it, and no reason to change it.
- Versions 0.4.8 to 0.4.10 came later and were not tested here.
- The questions are used up. Nobody may tune on them and report them again.

## For the next session
Explore, on other questions: v0.3's one-step forecast for the number of the local model, with the new page to explain it. Or let the program refuse a forecast that failed `market_bounds` and ask once more.
