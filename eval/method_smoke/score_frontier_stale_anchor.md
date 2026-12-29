### Score: stale_anchor (score-v0.2, method-v0.2)

diff = loss(agent) - loss(baseline); negative = the agent is better. 95% intervals: 2,000 resamples of whole clusters (cluster_id), only from 20 clusters; otherwise the number is labelled SMOKE. Each loss cell: mean / median / 5%-trimmed mean (share of the largest single record). The mean is the primary statistic; the trimmed mean leaves out 5% of the records at each end (none below 20 records). The other slices show the headline baseline only; the JSON has all.

Bank 20261212T082147Z: check_bank passed; files passed (4 files); labels passed (104 targets); D-54 passed.

**frontier:sonnet/claude-sonnet-5-5, stale_anchor** (target price_at_as_of; headline baseline anchor; pending 0, no target 0; q clipped to [0.01, 0.99] for the log losses: 0)

Price pool, liquid: n 24, median 0.245, mean 0.315.

| slice | loss | records | events | clusters | agent | baseline | baseline loss | difference | 95% CI of the mean |
|---|---|---|---|---|---|---|---|---|---|
| primary (unflagged) | kl | 4 | 4 | 4 | 0.0015 / 0.0000 / 0.0015 (100%) | **anchor** | 0.0015 / 0.0000 / 0.0015 (100%) | -0.0000 / +0.0000 / -0.0000 (100%) | SMOKE |
| primary (unflagged) | kl | 4 | 4 | 4 | 0.0015 / 0.0000 / 0.0015 (100%) | uniform | 0.2243 / 0.1897 / 0.2243 (48%) | -0.2227 / -0.1866 / -0.2227 (48%) | SMOKE |
| primary (unflagged) | kl | 4 | 4 | 4 | 0.0015 / 0.0000 / 0.0015 (100%) | own_base_rate | 0.0015 / 0.0000 / 0.0015 (100%) | -0.0000 / +0.0000 / -0.0000 (100%) | SMOKE |
| flagged | kl | 2 | 2 | 2 | 0.0152 / 0.0152 / 0.0152 (96%) | **anchor** | 0.0039 / 0.0039 / 0.0039 (86%) | +0.0113 / +0.0113 / +0.0113 (100%) | SMOKE |
| all | kl | 6 | 6 | 6 | 0.0061 / 0.0006 / 0.0061 (80%) | **anchor** | 0.0023 / 0.0006 / 0.0023 (48%) | +0.0038 / +0.0000 / +0.0038 (100%) | SMOKE |
| flagged:near_target | kl | 2 | 2 | 2 | 0.0152 / 0.0152 / 0.0152 (96%) | **anchor** | 0.0039 / 0.0039 / 0.0039 (86%) | +0.0113 / +0.0113 / +0.0113 (100%) | SMOKE |
| flagged:odds_pattern | kl | 1 | 1 | 1 | 0.0293 / 0.0293 / 0.0293 (100%) | **anchor** | 0.0066 / 0.0066 / 0.0066 (100%) | +0.0227 / +0.0227 / +0.0227 (100%) | SMOKE |
