Benchmark skill-bench-1 (snapshot 20261217T181316Z, as_of 2026-12-17T18:13:16Z): SMOKE (n = 20): a pilot result, not a final claim

| arm | results | primary (no leak flag) | leak-flagged | runs that saw a denied site listed | valid records | mean KL | median KL | schema fail (first/final) | tool errors | mean wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| S+M | 20 | 18 | 2 | 2 | 0.9 | 0.08317 | 0.05008 | 0/0 | 0 | 18.5 |
| S | 20 | 19 | 1 | 4 | 0.95 | 0.17949 | 0.12415 | 0/0 | 0 | 17.8 |
| P | 20 | 19 | 1 | 0 | 1.0 | 0.16688 | 0.0244 | 0/0 | 0 | 14.6 |
| BR | 20 | 20 | 0 | 0 | 1.0 | 0.34282 | 0.39343 | 0/0 | 0 | None |
| S+M-GKG | 20 | 19 | 1 | 0 | 1.0 | 0.08444 | 0.03922 | 0/0 | 0 | 26.6 |
| L30+M | 20 | 20 | 0 | 0 | 1.0 | 0.11747 | 0.04546 | 3/0 | 0 | 272.0 |
| L8+M | 20 | 20 | 0 | 0 | 0.95 | 0.32382 | 0.11448 | 2/1 | 0 | 25.6 |

Paired KL differences (negative = the first arm is closer to the crowd price); cluster-bootstrap 95% CI:

| pair | n | mean diff | median diff | 95% CI | first arm better on |
|---|---|---|---|---|---|
| S+M - P | 17 | -0.10746 | 0.00512 | [-0.29041, 0.02403] | 8/17 |
| S+M - S | 17 | -0.11055 | -0.05826 | [-0.2185, -0.0325] | 14/17 |
| S+M - BR | 18 | -0.28668 | -0.32717 | [-0.40232, -0.17568] | 15/18 |
| L30+M - S+M-GKG | 19 | 0.01004 | -0.00036 | [-0.01803, 0.04372] | 11/19 |
| L30+M - P | 19 | -0.0448 | -0.00201 | [-0.1872, 0.08497] | 10/19 |
| L30+M - BR | 20 | -0.22535 | -0.13849 | [-0.35029, -0.10881] | 16/20 |
| L8+M - L30+M | 20 | 0.20635 | 0.04583 | [0.03439, 0.41744] | 5/20 |
| S+M-GKG - S+M | 17 | 0.00802 | 0.00137 | [-0.04474, 0.0661] | 8/17 |