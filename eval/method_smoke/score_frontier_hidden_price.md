### Score: hidden_price (score-v0.2, method-v0.2)

diff = loss(agent) - loss(baseline); negative = the agent is better. 95% intervals: 2,000 resamples of whole clusters (cluster_id), only from 20 clusters; otherwise the number is labelled SMOKE. Each loss cell: mean / median / 5%-trimmed mean (share of the largest single record). The mean is the primary statistic; the trimmed mean leaves out 5% of the records at each end (none below 20 records). The other slices show the headline baseline only; the JSON has all.

Bank 20261212T082147Z: check_bank passed; files passed (4 files); labels passed (104 targets); D-54 passed.

**frontier:sonnet/claude-sonnet-5-5, hidden_price** (target price_at_as_of; headline baseline stratum_base_rate; pending 0, no target 0; q clipped to [0.01, 0.99] for the log losses: 0)

Price pool, liquid: n 40, median 0.217, mean 0.368.

| slice | loss | records | events | clusters | agent | baseline | baseline loss | difference | 95% CI of the mean |
|---|---|---|---|---|---|---|---|---|---|
| primary (unflagged) | kl | 9 | 9 | 9 | 0.0775 / 0.0711 / 0.0775 (37%) | **stratum_base_rate** | 0.2897 / 0.2619 / 0.2897 (33%) | -0.2122 / -0.2552 / -0.2122 (35%) | SMOKE |
| primary (unflagged) | kl | 9 | 9 | 9 | 0.0775 / 0.0711 / 0.0775 (37%) | uniform | 0.2734 / 0.2294 / 0.2734 (22%) | -0.1959 / -0.1216 / -0.1959 (24%) | SMOKE |
| primary (unflagged) | kl | 9 | 9 | 9 | 0.0775 / 0.0711 / 0.0775 (37%) | own_base_rate | 0.1506 / 0.0102 / 0.1506 (52%) | -0.0731 / -0.0070 / -0.0731 (45%) | SMOKE |
| flagged | kl | 3 | 3 | 3 | 0.0545 / 0.0287 / 0.0545 (80%) | **stratum_base_rate** | 0.2508 / 0.2201 / 0.2508 (69%) | -0.1964 / -0.0891 / -0.1964 (83%) | SMOKE |
| all | kl | 12 | 12 | 12 | 0.0717 / 0.0499 / 0.0717 (30%) | **stratum_base_rate** | 0.2800 / 0.2410 / 0.2800 (25%) | -0.2083 / -0.1721 / -0.2083 (28%) | SMOKE |
| flagged:near_target | kl | 3 | 3 | 3 | 0.0545 / 0.0287 / 0.0545 (80%) | **stratum_base_rate** | 0.2508 / 0.2201 / 0.2508 (69%) | -0.1964 / -0.0891 / -0.1964 (83%) | SMOKE |
| flagged:odds_pattern | kl | 3 | 3 | 3 | 0.0545 / 0.0287 / 0.0545 (80%) | **stratum_base_rate** | 0.2508 / 0.2201 / 0.2508 (69%) | -0.1964 / -0.0891 / -0.1964 (83%) | SMOKE |
