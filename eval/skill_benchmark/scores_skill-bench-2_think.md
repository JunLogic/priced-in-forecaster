Benchmark skill-bench-2 (snapshot 20261218T042115Z, as_of 2026-12-18T04:21:15Z): SMOKE (n = 20): a pilot result, not a final claim

| arm | results | primary (no leak flag) | leak-flagged | runs that saw a denied site listed | valid records | mean KL | median KL | schema fail (first/final) | tool errors | mean wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| P | 20 | 19 | 1 | 1 | 1.0 | 0.1464 | 0.03887 | 0/0 | 0 | 12.7 |
| S+M-GKG | 20 | 20 | 0 | 0 | 1.0 | 0.08159 | 0.01994 | 0/0 | 0 | 34.5 |
| L30+M | 20 | 20 | 0 | 0 | 0.95 | 0.09506 | 0.03615 | 2/0 | 0 | 236.9 |
| L30S+M | 20 | 20 | 0 | 0 | 0.7 | 0.26676 | 0.0828 | 0/0 | 0 | 69.4 |
| L30T+M | 20 | 20 | 0 | 0 | 0.85 | 0.10654 | 0.04747 | 4/1 | 0 | 344.7 |

Paired KL differences (negative = the first arm is closer to the crowd price); cluster-bootstrap 95% CI:

| pair | n | mean diff | median diff | 95% CI | first arm better on |
|---|---|---|---|---|---|
| L30+M - S+M-GKG | 20 | 0.01346 | 0.00189 | [-0.02871, 0.05415] | 9/20 |
| L30+M - P | 19 | -0.05577 | -0.00262 | [-0.20271, 0.07056] | 10/19 |
| S+M-GKG - P | 19 | -0.06055 | -0.01739 | [-0.18129, 0.04713] | 12/19 |
| L30S+M - S+M-GKG | 20 | 0.18517 | 0.04986 | [0.01384, 0.40366] | 6/20 |
| L30S+M - P | 19 | 0.07965 | 0.04661 | [-0.03963, 0.21015] | 5/19 |
| L30S+M - L30+M | 20 | 0.1717 | 0.00943 | [-0.00782, 0.4234] | 8/20 |
| L30T+M - L30+M | 20 | 0.01148 | 0.0 | [-0.02891, 0.05601] | 9/20 |
| L30T+M - S+M-GKG | 20 | 0.02495 | 0.01472 | [-0.03772, 0.07977] | 8/20 |
| L30T+M - P | 19 | -0.04207 | -0.00032 | [-0.21371, 0.11629] | 10/19 |
| L30T+M - L30S+M | 20 | -0.16022 | -0.01424 | [-0.4239, 0.02575] | 11/20 |