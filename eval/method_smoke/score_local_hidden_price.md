### Score: hidden_price (score-v0.2, method-v0.2)

diff = loss(agent) - loss(baseline); negative = the agent is better. 95% intervals: 2,000 resamples of whole clusters (cluster_id), only from 20 clusters; otherwise the number is labelled SMOKE. Each loss cell: mean / median / 5%-trimmed mean (share of the largest single record). The mean is the primary statistic; the trimmed mean leaves out 5% of the records at each end (none below 20 records). The other slices show the headline baseline only; the JSON has all.

Bank 20261212T082147Z: check_bank passed; files passed (4 files); labels passed (104 targets); D-54 passed.

**local:qwen3:8b, hidden_price** (target price_at_as_of; headline baseline stratum_base_rate; pending 0, no target 0; q clipped to [0.01, 0.99] for the log losses: 1)

Price pool, liquid: n 40, median 0.217, mean 0.368.

| slice | loss | records | events | clusters | agent | baseline | baseline loss | difference | 95% CI of the mean |
|---|---|---|---|---|---|---|---|---|---|
| primary (unflagged) | kl | 10 | 10 | 10 | 0.4591 / 0.2614 / 0.4591 (30%) | **stratum_base_rate** | 0.3033 / 0.2410 / 0.3033 (28%) | +0.1558 / +0.1071 / +0.1558 (28%) | SMOKE |
| primary (unflagged) | kl | 10 | 10 | 10 | 0.4591 / 0.2614 / 0.4591 (30%) | uniform | 0.2267 / 0.2111 / 0.2267 (24%) | +0.2324 / +0.0289 / +0.2324 (30%) | SMOKE |
| primary (unflagged) | kl | 10 | 10 | 10 | 0.4591 / 0.2614 / 0.4591 (30%) | own_base_rate | 0.5205 / 0.4831 / 0.5205 (26%) | -0.0614 / +0.0000 / -0.0614 (74%) | SMOKE |
| flagged | | 0 | 0 | 0 | | | | | |
| all | kl | 10 | 10 | 10 | 0.4591 / 0.2614 / 0.4591 (30%) | **stratum_base_rate** | 0.3033 / 0.2410 / 0.3033 (28%) | +0.1558 / +0.1071 / +0.1558 (28%) | SMOKE |
