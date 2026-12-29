# Range sharpness, fresh window 13–27 Nov 2026 (saved records, padding ±16.6 pp)

Raw = input + model spread recovered from the saved padded range. Ranges in a cell are bounds over sides clipped at 0 or 1 (see module docstring). Brackets: event-clustered 95% CI, 2,000 draws, seed 0 (for a bounded rate, the lower CI of the lower bound and upper CI of the upper bound).

## All answered tasks (bounds where a side was clipped)

| Cohort | Arm | Answered · events | Clipped answers | Raw spread hit rate [95% CI] | Raw median width, pp | 90% band (dev-fitted) hit rate [95% CI] | Band median width, pp |
|---|---|---:|---:|---|---:|---|---:|
| New events (strict D-22) | Calculator-only | 621 · 24 | 389 | 373–493/621 · 60.1–79.4% [49.9%, 87.6%] | 4.9–12.0 | 606/621 · 97.6% [91.7%, 100.0%] | 37.4 |
| New events (strict D-22) | Calculator+fallback | 642 · 24 | 393 | 375–495/642 · 58.4–77.1% [47.9%, 86.2%] | 4.7–11.6 | 620/642 · 96.6% [90.8%, 99.7%] | 37.4 |
| Continuing events, unseen dates (temporal holdout only) | Calculator-only | 4299 · 135 | 2985 | 1649–2647/4299 · 38.4–61.6% [31.6%, 68.5%] | 4.4–11.2 | 3758/4299 · 87.4% [81.8%, 92.5%] | 36.7 |
| Continuing events, unseen dates (temporal holdout only) | Calculator+fallback | 6921 · 196 | 5130 | 1789–3125/6921 · 25.8–45.2% [21.0%, 51.1%] | 2.1–6.8 | 5505/6921 · 79.5% [74.2%, 84.2%] | 29.9 |
| Both cohorts | Calculator-only | 4920 · 159 | 3374 | 2022–3140/4920 · 41.1–63.8% [35.2%, 69.7%] | 4.5–11.2 | 4364/4920 · 88.7% [83.5%, 93.1%] | 37.2 |
| Both cohorts | Calculator+fallback | 7563 · 220 | 5523 | 2164–3620/7563 · 28.6–47.9% [23.7%, 53.5%] | 2.8–6.9 | 6125/7563 · 81.0% [75.9%, 85.4%] | 31.7 |

## Exact subset: answers whose padded range was clipped on neither side

Here the raw spread is recovered exactly. The subset leans towards mid-range prices (both ends at least 16.6 pp from 0 and 1), so it is not representative of all answers.

| Cohort | Arm | Answered · events | Clipped answers | Raw spread hit rate [95% CI] | Raw median width, pp | 90% band (dev-fitted) hit rate [95% CI] | Band median width, pp |
|---|---|---:|---:|---|---:|---|---:|
| New events (strict D-22) | Calculator-only | 232 · 21 | 0 | 143/232 · 61.6% [49.3%, 72.7%] | 4.4 | 217/232 · 93.5% [79.9%, 100.0%] | 37.6 |
| New events (strict D-22) | Calculator+fallback | 249 · 21 | 0 | 145/249 · 58.2% [46.4%, 70.4%] | 4.3 | 229/249 · 92.0% [79.3%, 99.1%] | 37.5 |
| Continuing events, unseen dates (temporal holdout only) | Calculator-only | 1314 · 71 | 0 | 503/1314 · 38.3% [28.9%, 47.4%] | 6.5 | 1070/1314 · 81.4% [71.9%, 89.1%] | 39.7 |
| Continuing events, unseen dates (temporal holdout only) | Calculator+fallback | 1791 · 105 | 0 | 526/1791 · 29.4% [21.6%, 37.2%] | 4.7 | 1252/1791 · 69.9% [60.8%, 78.1%] | 37.9 |
| Both cohorts | Calculator-only | 1546 · 92 | 0 | 646/1546 · 41.8% [33.8%, 49.7%] | 6.1 | 1287/1546 · 83.2% [75.3%, 90.2%] | 39.3 |
| Both cohorts | Calculator+fallback | 2040 · 126 | 0 | 671/2040 · 32.9% [25.5%, 40.2%] | 4.6 | 1481/2040 · 72.6% [64.5%, 80.2%] | 37.8 |
