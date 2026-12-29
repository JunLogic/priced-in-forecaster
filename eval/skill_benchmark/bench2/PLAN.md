# skill-bench-2: the plan, written before any run (18 Dec 2026, Prompt 79)

Everything here is SMOKE. The yardstick is the crowd price of the hidden target at the snapshot time, not the outcome.

- **Tasks.** 20 new hidden-price tasks from snapshot `20261218T042115Z` (see `frozen.json`), seed `skill-bench-2-20261218`,
  `tasks.json` sha256 `051b01f79495bdd21a3d14295576ef6105e33125168bfbcb69ebe47f9a0fbdca`. They share no event and no series with
  the pilot's pulls 1-3, M5 or skill-bench-1. Same eligibility rules as bench-1.
- **Arms.** S+M-GKG and P (Sonnet 5.5, 20 runs each), L30+M (qwen3:30b-a3b, same local mode as bench-1), then L30S+M (the same
  model, but the runner makes it write at least 2 news searches first; structured output, so no thinking block).
- **Pooled contrasts (bench-1 + bench-2, n about 40), in this order:** S+M-GKG - P; L30+M - S+M-GKG. Paired mean KL difference on
  tasks without a leak flag, cluster bootstrap 95% CI (cluster = series). A contrast counts as shown only if its CI excludes 0.
  Two contrasts, no multiplicity correction; both are reported whatever they show.
- **Secondary, bench-2 only:** L30S+M - L30+M, L30S+M - S+M-GKG.
- **What changed since bench-1** (so pooling mixes two versions): harness-v0.2 and prompt judge-v3 add the bound rule of D-92.5
  (one prompt sentence; a q outside a hard market bound fails without a stated reason). KL is computed on every q, valid or not,
  as in bench-1. Valid rates are reported per bank.
- **News.** S+M-GKG and the local arms search the GDELT snapshot `refresh-20261217T1130Z`. It ends about 17 hours before this
  as_of (7 hours in bench-1). P searches the live web, so P has fresher news.
- **No re-runs.** Each task runs once per arm; a code crash before any model call may be retried and is reported.
