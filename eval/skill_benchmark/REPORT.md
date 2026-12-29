# Skill benchmark: SMOKE (two banks, 40 questions)

**A pilot result, not a final claim.** No question has resolved. The yardstick is the crowd price of the hidden target at the
snapshot time (KL(crowd || q), lower is better), not the outcome. 18 and 21 Dec 2026, Prompts 73 to 82b.

## Corrections (23 Dec 2026, review of PR #45). The runs and tables below stay as they were run, with harness-v0.2
- **The market bounds in these runs were too strict** (taken from mid prices, not from bids and asks). The crowd price
  itself lies outside its bound on 6 of the 40 tasks. The bound rule pushed one task (KXARGENTINAPRES-27-PBULL, crowd
  0.038) to q = 0.000001 in S+M-GKG and L30+M. All 6 invalid L30S+M records failed on this check, so do not read that
  valid rate as the model's fault alone.
- **The valid rates of S+M-GKG, L30+M and L8+M are each up to one task too high per bank:** 5 of 100 records passed only
  because a large push that the model had sized itself was counted as computed by code.
- **KL clips both prices at 0.01**, so a q of 0.000001 costs no more than 0.01. With a clip at 1e-6 the pooled
  S+M-GKG - P is -0.065, CI [-0.161, 0.016], instead of -0.074, CI [-0.162, 0.005]. The conclusions stay.
- **3 of the 40 tasks showed the model a twin of the target by the project's rule** (KXU3, KXHORMUZPEAK,
  KXSTARSHIPSPACE). None is the same question.
- harness-v0.3 fixes the bounds, the counting of large pushes and the twins; the KL clip is unchanged. No benchmark has been run
  with it.

## What can be said (wording of D-92.6)
- **Markets help:** inside the harness, the same model with the market inputs beats itself without them. S+M - S = -0.111,
  95% CI [-0.219, -0.033], n = 17 (bench-1 only).
- **Local ≈ frontier with equal tools:** L30+M - S+M-GKG = +0.010, CI [-0.018, 0.044], n = 19 in bench-1. With bench-2 added:
  +0.012, CI [-0.014, 0.039], n = 39. The free local model is level with Sonnet when both have the same inputs.
- **Not yet significant: the harness against plain Sonnet.** S+M - P = -0.107, CI [-0.290, 0.024], n = 17 (bench-1). The planned
  pooled test with the offline news, S+M-GKG - P, gives -0.074, CI [-0.162, 0.005], n = 37: closer to the crowd on 23 of 37, but
  the interval still crosses 0. Doubling the questions did not settle it.

- **Letting the local model search with its thinking on works, but shows no gain.** L30T+M - L30+M = +0.011, CI [-0.029, 0.056], n = 20
  (bench-2, 21 Dec). It stays an option, not the default.

# Part 0. Local model with thinking on while it searches (21 Dec, Prompt 82b)

**The fault.** The local model's chat template always opens a thinking block. The harness asked the server for "no thinking", so the
reasoning came back as ordinary text with a finished answer in it, and the search round ended without a search (0 searches in 40 runs).
With thinking on, the server separates reasoning, tool calls and answer, and it still enforces the answer's JSON format.

**The run.** Plan committed before any run: `bench2/PLAN_local_think.md`. Same 20 questions, snapshot, news index and settings as L30+M on
18 Dec. 20 runs, no re-runs, no crashes, no leak flags. L30+M, Sonnet and P were not run again.

| | L30T+M (new) | L30+M (18 Dec) |
|---|---|---|
| runs with at least 2 searches by its own tool calls | 20 of 20 | 0 of 20 |
| valid records | 17 of 20 | 19 of 20 |
| mean KL (lower is better) | 0.107 | 0.095 |
| median KL | 0.047 | 0.036 |
| first answer failed the checks | 4 | 2 |
| calls cut off at the token limit | 5 | no limit set |
| mean seconds per forecast | 345 | 237 |

| pair | n | mean KL difference | 95% CI | shown? |
|---|---|---|---|---|
| **L30T+M - L30+M (main)** | 20 | +0.011 | [-0.029, 0.056] | no difference seen |
| L30T+M - S+M-GKG | 20 | +0.025 | [-0.038, 0.080] | no difference seen |
| L30T+M - P | 19 | -0.042 | [-0.214, 0.116] | no difference seen |
| L30T+M - L30S+M | 20 | -0.160 | [-0.424, 0.026] | no, the CI crosses 0 |

**Reading (SMOKE).**
- The searches now happen, but they do not bring the forecast closer to the crowd price. "No difference seen" is not proof of equality:
  with 20 questions it could be up to about 0.06 worse or 0.03 better.
- The default rule, fixed before the run, asked for at least 19 valid records and a mean KL no higher than L30+M's. Both fail, so
  `ollama:qwen3:30b-a3b` stays as it was and the new mode is `ollama-think:qwen3:30b-a3b`.
- The 3 invalid records: two left the range that related markets allow without giving a reason (L30+M also failed on one of these
  questions), and one was cut off while thinking and then had no repair left.
- That last weakness was fixed after the run (a cut-off answer no longer uses up the repair). The fix has tests but **no benchmark**:
  the numbers above are from the code before it, commit `9af32f3`.
- The forced searches of 18 Dec (L30S+M) also switched the thinking off, which made that test unclear. L30T+M searches with thinking on and
  its mean KL is 0.107 against 0.267. That fits the loss of thinking as the cause, not the searching, but the interval crosses 0.
- The times are not a clean comparison: test suites ran on the same PC during part of the new runs.

# Part 1. skill-bench-2 and the pooled test (Prompt 79)

## Setup
- Plan written and committed before any run: `bench2/PLAN.md`. 20 new hidden-price questions, no event or series shared with bench-1, the
  pilot's pulls 1-3 or M5. Snapshot `20261218T042115Z`. 20 runs per arm, no re-runs, no crashes.
- `frozen.json` holds the SHA-256 of `tasks.json` as written on this PC (CRLF line ends). Git stores it with LF, so a fresh clone
  hashes differently; the content is the same.
- New arm **L30S+M**: the same local model, but code makes it write at least 2 news searches first. The answers come as structured
  output, so the model has no thinking block. All 20 runs made 3 search calls; L30+M made none.
- Two versions are pooled: harness-v0.2 / judge-v3 (bench-2) adds the bound rule of D-92.5 to bench-1's version. KL is computed on every q.
- News: P searches the live web. The other arms use the offline index, which ends about 17 hours before this snapshot (7 hours in
  bench-1), so P had fresher news.

## Planned pooled contrasts (bench-1 + bench-2)

| pair | n | mean KL difference | 95% CI | shown? |
|---|---|---|---|---|
| S+M-GKG - P | 37 | -0.074 | [-0.162, 0.005] | **no**, the CI crosses 0 |
| L30+M - S+M-GKG | 39 | +0.012 | [-0.014, 0.039] | no difference seen |

Two planned contrasts, no correction for testing two. "No difference seen" is not proof of equality: the interval allows up to about 0.04
in the local model's disfavour.

## Secondary: does forced searching help the local model? (bench-2 only, n = 20)
- **No.** L30S+M - S+M-GKG = +0.185, CI [0.014, 0.404]: worse than Sonnet. L30S+M - L30+M = +0.172, CI [-0.008, 0.423]: it leans worse
  than the same model without the searches, not significant.
- Only 14 of 20 L30S+M records are valid (L30+M 19, Sonnet 20). All 6 failures are the new bound rule: q left the range that related
  markets allow, with no reason given. It used a median of 6.5 evidence items, against 3 for the other two arms.
- **This is not a clean test of searching:** forcing the searches also removed the thinking block (69 s per question instead of 237 s). Either
  change can be the cause.
- Keep L30+M as the local arm. L30S+M is an experiment, not a default.

## Tables

Benchmark skill-bench-2 (snapshot 20261218T042115Z, as_of 2026-12-18T04:21:15Z): SMOKE (n = 20): a pilot result, not a final claim

| arm | results | primary (no leak flag) | leak-flagged | runs that saw a denied site listed | valid records | mean KL | median KL | schema fail (first/final) | tool errors | mean wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| P | 20 | 19 | 1 | 1 | 1.0 | 0.1464 | 0.03887 | 0/0 | 0 | 12.7 |
| S+M-GKG | 20 | 20 | 0 | 0 | 1.0 | 0.08159 | 0.01994 | 0/0 | 0 | 34.5 |
| L30+M | 20 | 20 | 0 | 0 | 0.95 | 0.09506 | 0.03615 | 2/0 | 0 | 236.9 |
| L30S+M | 20 | 20 | 0 | 0 | 0.7 | 0.26676 | 0.0828 | 0/0 | 0 | 69.4 |

Paired KL differences (negative = the first arm is closer to the crowd price); cluster-bootstrap 95% CI:

| pair | n | mean diff | median diff | 95% CI | first arm better on |
|---|---|---|---|---|---|
| L30+M - S+M-GKG | 20 | 0.01346 | 0.00189 | [-0.02871, 0.05415] | 9/20 |
| L30+M - P | 19 | -0.05577 | -0.00262 | [-0.20271, 0.07056] | 10/19 |
| S+M-GKG - P | 19 | -0.06055 | -0.01739 | [-0.18129, 0.04713] | 12/19 |
| L30S+M - S+M-GKG | 20 | 0.18517 | 0.04986 | [0.01384, 0.40366] | 6/20 |
| L30S+M - P | 19 | 0.07965 | 0.04661 | [-0.03963, 0.21015] | 5/19 |
| L30S+M - L30+M | 20 | 0.1717 | 0.00943 | [-0.00782, 0.4234] | 8/20 |

### Both banks pooled

Benchmark skill-bench-1 + skill-bench-2 (snapshot 20261217T181316Z, 20261218T042115Z, as_of 2026-12-17T18:13:16Z, 2026-12-18T04:21:15Z): SMOKE (n = 40): a pilot result, not a final claim

| arm | results | primary (no leak flag) | leak-flagged | runs that saw a denied site listed | valid records | mean KL | median KL | schema fail (first/final) | tool errors | mean wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| S+M | 20 | 18 | 2 | 2 | 0.9 | 0.08317 | 0.05008 | 0/0 | 0 | 18.5 |
| S | 20 | 19 | 1 | 4 | 0.95 | 0.17949 | 0.12415 | 0/0 | 0 | 17.8 |
| P | 40 | 38 | 2 | 1 | 1.0 | 0.15664 | 0.03105 | 0/0 | 0 | 13.6 |
| BR | 20 | 20 | 0 | 0 | 1.0 | 0.34282 | 0.39343 | 0/0 | 0 | None |
| S+M-GKG | 40 | 39 | 1 | 0 | 1.0 | 0.08298 | 0.02696 | 0/0 | 0 | 30.5 |
| L30+M | 40 | 40 | 0 | 0 | 0.975 | 0.10626 | 0.03667 | 5/0 | 0 | 254.5 |
| L30S+M | 20 | 20 | 0 | 0 | 0.7 | 0.26676 | 0.0828 | 0/0 | 0 | 69.4 |
| L8+M | 20 | 20 | 0 | 0 | 0.95 | 0.32382 | 0.11448 | 2/1 | 0 | 25.6 |

Paired KL differences (negative = the first arm is closer to the crowd price); cluster-bootstrap 95% CI:

| pair | n | mean diff | median diff | 95% CI | first arm better on |
|---|---|---|---|---|---|
| S+M - P | 17 | -0.10746 | 0.00512 | [-0.29041, 0.02403] | 8/17 |
| S+M - S | 17 | -0.11055 | -0.05826 | [-0.2185, -0.0325] | 14/17 |
| S+M - BR | 18 | -0.28668 | -0.32717 | [-0.40232, -0.17568] | 15/18 |
| L30+M - S+M-GKG | 39 | 0.01179 | -4e-05 | [-0.01368, 0.03889] | 20/39 |
| L30+M - P | 38 | -0.05029 | -0.00207 | [-0.15753, 0.0424] | 20/38 |
| L30+M - BR | 20 | -0.22535 | -0.13849 | [-0.35029, -0.10881] | 16/20 |
| L8+M - L30+M | 20 | 0.20635 | 0.04583 | [0.03439, 0.41744] | 5/20 |
| S+M-GKG - S+M | 17 | 0.00802 | 0.00137 | [-0.04474, 0.0661] | 8/17 |
| S+M-GKG - P | 37 | -0.07432 | -0.00552 | [-0.16231, 0.00523] | 23/37 |
| S+M-GKG - BR | 19 | -0.24803 | -0.17359 | [-0.37115, -0.13581] | 15/19 |
| L30S+M - S+M-GKG | 20 | 0.18517 | 0.04986 | [0.01384, 0.40366] | 6/20 |
| L30S+M - P | 19 | 0.07965 | 0.04661 | [-0.03963, 0.21015] | 5/19 |
| L30S+M - L30+M | 20 | 0.1717 | 0.00943 | [-0.00782, 0.4234] | 8/20 |

# Part 2. skill-bench-1 (n = 20, 17 Dec)

Prompt 73 (finished by Prompts 75 and 76), 18 Dec 2026. **A pilot result, not a final claim.** No question has resolved; the
yardstick is the crowd price of the hidden target at the snapshot time (KL(crowd || q)), not the outcome.

## Setup
- Snapshot `20261217T181316Z` (Kalshi public API; 42,569 priced rows). Bank drawn once with seed `skill-bench-20261218`,
  frozen before any run: `tasks.json` sha256 `dcb5a5fc250288ba9d57852ab4d2a42e52c2e1e754861178ba52711d1ee096e1`.
- 20 hidden-price tasks: thin or middle liquidity, non-sports, D-54 clean, deadline 3-400 days, at least one related
  market, one per series, disjoint from the pilot's pulls 1-3 and M5 (and their twins). 964 eligible.
- Arms (code: `src/implied/method/harness/`; the local backend `local.py` is on branch forecast-local):
  - **S+M**: harness + market inputs, Sonnet 5.5 judgement (judge-v2), WebSearch.
  - **P**: plain Sonnet 5.5 with WebSearch and a minimal prompt (no harness).
  - **BR**: the code's base rate p0 alone.
  - **S+M-GKG**: as S+M but news only from the offline GDELT index (`refresh-20261217T1130Z`). 4 tasks ran in
    Prompt 75 and the other 16 in Prompt 76 (`--resume`, same code apart from `local.py`, same snapshot and bank).
  - **L30+M / L8+M**: harness + market inputs, local qwen3:30b-a3b / qwen3:8b through ollama (structured output,
    native `news_search` tool over the same GDELT index, one repair retry).
  - **S**: the harness without market inputs (Step B dropped), Sonnet 5.5, WebSearch. Run in Prompt 76 (20 runs).
- Leak flags: the standard scanner settings (`leak.scan_text` with the question's wording numbers, the percent rule and
  family prices), on every tool output. Flagged runs are reported and kept out of the primary numbers and of the paired
  tests. A first, stricter pass (any number near the key terms, any denied site listed) flagged 6 S+M and 2 P runs;
  "denied site listed" counts runs where a search result list showed a denied site (cmegroup.com).
- One code crash (KXRAINNYE: every ladder rung at the target's strike) was fixed (24021de) and those tasks re-run in
  S+M and L8+M; no model output existed for them.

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

## Reading
- **Market inputs help inside the harness: S+M beats S** (-0.111, CI [-0.219, -0.033], closer on 14 of 17). This is
  the cleanest comparison here: the same prompt, model and web search, with and without Step B. SMOKE, n = 17.
- **S+M does not clearly beat plain Sonnet (P).** Mean KL is lower (-0.107) but the 95% CI [-0.290, 0.024] crosses 0,
  the median difference is about 0 (+0.005) and S+M is closer on only 8 of 17 tasks. P is often very close to the crowd
  (median KL 0.024) and loses big on a few tasks. S (the harness without markets, 0.179) is no better than P (0.167):
  the harness structure alone does not help here; the market inputs do.
- Both S+M and L30+M clearly beat the base rate alone (CIs well below 0).
- **With equal tools, the local qwen3:30b-a3b is level with Sonnet:** L30+M - S+M(GKG) = +0.010, CI [-0.018, 0.044],
  n = 19. L30+M is also about level with P (-0.045, CI [-0.187, 0.085]), at 100% valid records, but takes ~4.5 min
  per forecast. **L8+M is clearly worse than L30+M** (+0.206, CI [0.034, 0.417]).
- GDELT news instead of web search changes nothing visible for Sonnet: S+M-GKG - S+M = +0.008, CI [-0.045, 0.066].
- The local models never called the news tool (0 calls in 40 runs): their forecasts used the base rate, market inputs
  and the GDELT headlines code put in the pack.
- Every number is SMOKE: 20 tasks, one snapshot, the crowd price as the yardstick (not outcomes).
