# Haiku teacher forecasts: description (Prompt 22)

All forecasts are `memory_contaminated_possible: true` (D-69). No truth, no KL, no scoring: this describes the teacher's own numbers.

## Parse, re-ask, fallback

| arm | group | tasks | ok first | ok after re-ask | fallback | re-ask rate |
|---|---|---:|---:|---:|---:|---:|
| HP | all | 4225 | 4225 | 0 | 0 | 0.0 |
| HP | split=train | 3621 | 3621 | 0 | 0 | 0.0 |
| HP | split=tune | 604 | 604 | 0 | 0 | 0.0 |
| HP | stratum=hidden-event | 678 | 678 | 0 | 0 | 0.0 |
| HP | stratum=isolated | 1432 | 1432 | 0 | 0 | 0.0 |
| HP | stratum=ladder | 1069 | 1069 | 0 | 0 | 0.0 |
| HP | stratum=siblings | 1046 | 1046 | 0 | 0 | 0.0 |
| HP0 | all | 4225 | 4225 | 0 | 0 | 0.0 |
| HP0 | split=train | 3621 | 3621 | 0 | 0 | 0.0 |
| HP0 | split=tune | 604 | 604 | 0 | 0 | 0.0 |
| HP0 | stratum=hidden-event | 678 | 678 | 0 | 0 | 0.0 |
| HP0 | stratum=isolated | 1432 | 1432 | 0 | 0 | 0.0 |
| HP0 | stratum=ladder | 1069 | 1069 | 0 | 0 | 0.0 |
| HP0 | stratum=siblings | 1046 | 1046 | 0 | 0 | 0.0 |

## p distribution

| arm | group | n | mean | sd | p10 | median | p90 |
|---|---|---:|---:|---:|---:|---:|---:|
| HP | all | 4225 | 0.2782 | 0.2618 | 0.03 | 0.2 | 0.7 |
| HP | split=train | 3621 | 0.2744 | 0.2657 | 0.03 | 0.18 | 0.72 |
| HP | split=tune | 604 | 0.3008 | 0.2363 | 0.04 | 0.25 | 0.62 |
| HP | stratum=hidden-event | 678 | 0.3207 | 0.2722 | 0.03 | 0.25 | 0.78 |
| HP | stratum=isolated | 1432 | 0.2072 | 0.2307 | 0.02 | 0.12 | 0.55 |
| HP | stratum=ladder | 1069 | 0.3146 | 0.2515 | 0.04 | 0.3 | 0.7 |
| HP | stratum=siblings | 1046 | 0.3105 | 0.2844 | 0.03 | 0.2 | 0.8 |
| HP0 | all | 4225 | 0.2765 | 0.2491 | 0.03 | 0.2 | 0.68 |
| HP0 | split=train | 3621 | 0.2747 | 0.2532 | 0.03 | 0.2 | 0.7 |
| HP0 | split=tune | 604 | 0.2875 | 0.2227 | 0.04 | 0.25 | 0.6 |
| HP0 | stratum=hidden-event | 678 | 0.3118 | 0.2525 | 0.04 | 0.25 | 0.7 |
| HP0 | stratum=isolated | 1432 | 0.2116 | 0.2309 | 0.03 | 0.1 | 0.6 |
| HP0 | stratum=ladder | 1069 | 0.3176 | 0.2357 | 0.04 | 0.3 | 0.65 |
| HP0 | stratum=siblings | 1046 | 0.3006 | 0.2659 | 0.03 | 0.2 | 0.75 |

## HP vs HP0

| group | tasks | logit corr | mean abs diff | mean diff (HP-HP0) | share equal |
|---|---:|---:|---:|---:|---:|
| all | 4225 | 0.8549 | 0.0859 | 0.0016 | 0.1841 |
| split=train | 3621 | 0.8691 | 0.0831 | -0.0003 | 0.1864 |
| split=tune | 604 | 0.7368 | 0.1028 | 0.0134 | 0.1705 |
| stratum=hidden-event | 678 | 0.8284 | 0.0981 | 0.0089 | 0.1608 |
| stratum=isolated | 1432 | 0.9012 | 0.0597 | -0.0044 | 0.2346 |
| stratum=ladder | 1069 | 0.7877 | 0.1097 | -0.003 | 0.1525 |
| stratum=siblings | 1046 | 0.8495 | 0.0895 | 0.0099 | 0.1625 |
