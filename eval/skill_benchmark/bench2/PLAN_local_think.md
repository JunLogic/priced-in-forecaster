# skill-bench-2, local model with thinking on while it searches: the plan, written before any run (21 Dec 2026, Prompt 82b)

Everything here is SMOKE: 20 questions, one snapshot, the crowd price of the hidden target as the yardstick, not the outcome.

- **Arm L30T+M** (`ollama-think:qwen3:30b-a3b`): L30+M with the tool-call fault fixed. Thinking is on in the search rounds (at least 2
  different `news_search` calls, at most 3) and in the structured answer. Everything else is the same as L30+M on 18 Dec: the 20 frozen
  tasks (`tasks.json` sha256 `051b01f7...`), snapshot `20261218T042115Z`, news index `refresh-20261217T1130Z`, harness-v0.2, prompt judge-v3
  plus one sentence that asks for the 2 searches, the same sampling settings and context size (16,384 tokens).
- **Not re-run:** L30+M, S+M-GKG and P keep their runs of 18 Dec.
- **Main contrast:** L30T+M - L30+M, paired mean KL difference on tasks without a leak flag, cluster bootstrap 95% CI (cluster = series).
  Shown only if the CI excludes 0. Reported whatever it says. L30T+M - S+M-GKG, - P and - L30S+M are secondary.
- **Also reported:** searches per run and how they were made (tool calls or the structured fallback), valid records, first-try schema
  failures, answers cut off while thinking, seconds per forecast.
- **Default rule, fixed now:** the new mode becomes the default of `--model ollama:qwen3:30b-a3b` only if it makes at least 2 searches by its
  own tool calls on at least 18 of 20 tasks, has at least as many valid records as L30+M (19 of 20), and its mean KL is not higher than
  L30+M's. Otherwise it stays an option (`ollama-think:`).
- **No re-runs.** Each task runs once. A code crash before any model call may be retried and is reported.
- Before this plan the new mode was tried only on a made-up question (a bridge in "Testville"), never on a benchmark task.
