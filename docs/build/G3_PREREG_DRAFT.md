# G3 pre-registration · December 2026 held-out window · H1 only (heuristic v1.2 vs v1.1)

**FINAL — STAGE 1 (text). Stage 2 (code) pending.**

Status: FINAL — STAGE 1 (text). Stage 2 (code) pending.

<!-- FREEZE-BLOCK START -->
**Freeze record.** Since the stage-1 commit the file has changed only in this block and by the dated amendment
appended at the end (Amendment 1, which governs where it says it overrides; see A1.8 for the reference copy).

- Stage 1 (text) commit: `8c3cb7d2bf4f1fa50c41d4f91fbfe301d5c5fc1c`, pushed to `origin/g3-prereg`.
- SHA-256 of this file at the stage-1 commit: `be82d4d0c2a66027e495ad8b982f35f34125b51960d58958f54f9a5e8d78a3a5`
  (`git show 8c3cb7d:docs/build/G3_PREREG_DRAFT.md | sha256sum`).
- Stage 1 time (UTC, commit time): 2026-12-05T23:32:45Z (6 December 2026, Australia/Melbourne).
- Stage 2 (code) commit: `a19c9abb5c24d5e568d916924995790dbd9cd718`, pushed to `origin/g3-prereg` (message "G3 stage-2 freeze: D-66 (code frozen at this commit)"; D-66 records the stage-2 decisions).
- Stage 2 time (UTC, commit time): 2026-12-06T08:12:21Z (6 December 2026, Australia/Melbourne).
- Test summary at the stage-2 code (3 usual deselections; GPU hidden, HF offline): 393 passed, 1 skipped, 3 deselected in 177.33s (0:02:57).
- pm.db SHA-256 (before and after the checks): `1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5`.
- Per A1.5 the December bar lifts at this pushed commit for Polymarket via the frozen pull script only, on or after 2027-01-04T00:00Z; Kalshi December data stays barred (D-49).
- Second collaborator: no read recorded at the stage-1 freeze.
- Changes to stage-1 rules since the stage-1 commit (DECISIONS entries): Amendment 1 (D-62; D-61 renumbers D-59).
- Amendment 1 commit: `7acd4496108c6d5aa5b4e32cf8285f1f2c8262c5`, pushed to `origin/g3-prereg`.
- **SHA-256 of this file at the Amendment 1 commit (the reference copy):** `f91f0062cd77c260def588869fcdefdfb77b40bf04e614d5efaa7cdf46268e79`
  (`git show 7acd449:docs/build/G3_PREREG_DRAFT.md | sha256sum`).
- Amendment 1 time (UTC, commit time): 2026-12-05T23:46:57Z (6 December 2026, Australia/Melbourne).
<!-- FREEZE-BLOCK END -->

Stage 1 freezes this text: hypothesis, population, window, sampling, statistics, slices, guards and pull command.
Stage 2 freezes the code (§13), built and tested on synthetic or train data only, before the data pull. Any stage-2
change to a stage-1 rule needs a new entry in `DECISIONS.md` and is disclosed in the report and in
`eval/TEST_LOG.md`. The text outside the freeze block is not edited after the stage-1 commit.

Nothing in the December window was read, on any venue, in writing this text, and nothing has been run on December
data. The first draft was written on 2026-12-02; this text applies the decisions of 2026-12-06 (D-55, D-58, D-59,
§12). The file keeps its draft-era name so that existing references stay valid.

This file replaces the earlier app-v1 template at this path (commit `09d52cf`: calculator-only vs heuristic, rule
P/R snapshot selection). That template is kept in git history. The part that still applies (snapshot sealing) is
carried into §5.

Modelled on `docs/build/G1G2_PREREG.md` (commit `18264d4`).

## 1. Decisions (verbatim, `docs/claude_project/DECISIONS.md`)

> D-55 (2026-12-06) Supersedes D-47. The learned matrix-completion arm is parked (kill rule committed in spike-mc 7089472 before val: no method beat v1.2; best M4s -0.022 [-0.044, +0.004] val). G3 tests H1 only (v1.2 vs v1.1) at full alpha; H2 is dropped. The learned-parent question is recorded as a negative result for this setup (oracle ceiling small inside the spec language; MC loses outside it) unless a learned arm brings train-only evidence of a gain >= its H2 threshold before the G3 pre-registration is frozen. If such evidence arrives before the freeze, H2 may be added in its own section of the pre-registration. Why: MC_SPIKE.md, ROUTER_AND_FAILURES.md, SHRINKAGE.md; D-47 as recorded attached the "unless" clause to dropping H2 and said "a new learned arm", which is not what was meant. Rejected: building new learned arms for the December window.

> D-58 (2026-12-06) G3 pre-registration: two-stage freeze; the overall mean is primary and strata are secondary, which departs from D-45's "primary analysis siblings + hidden-event where relevant" wording; Q5b December-only pull dates. Why: supply (most closed slots under rolled-forward dates go to events that end before December) and no December data is read before the pull. Stage 1 freezes the full text of docs/build/G3_PREREG_DRAFT.md; stage 2 freezes the code (split, event-balanced builder, scorer with guards, pull script), built and tested on synthetic or train data only, before the pull; any stage-2 change to a stage-1 rule needs a new entry and is disclosed. Settled with it (architecture chat under Arjun's delegation, 6 Dec; Q13 is Arjun's call): ingest selection kept and described as it is (volume-ranked events, top 25 markets per event, $20k floor, all at pull time; last as-of = min(last price, close_time) - 10 d); command is `implied forecaster ingest`; pm.db command recorded as RECONSTRUCTED, not proven: `implied forecaster ingest --db pm.db --closed-from 2026-06-01 --closed-to 2026-11-11 --events 700 --active-events 300 --min-volume 20000`; December pull: `implied forecaster ingest --db pm-2027-01.db --closed-from 2026-12-08 --closed-to 2027-01-02 --events 700 --active-events 300 --min-volume 20000`, on or after 2027-01-02 UTC, holder Arjun, SHA-256 recorded before any task is built, sealed by a second person if the collaborator agrees, otherwise disclosed as not sealed. Pass = 95% two-sided lower bound > 0 (one-sided alpha 0.025); as-of 8-24 Dec 2026, truth +7 d; run only if N >= 800 and E >= 100, equal strata q = min(800, smallest stratum), so a fallback run is below D-45's 3,200; seeded round-robin over events within each stratum; no H2; split seed 404 (builder seed 4040); frozen v1.2 (d20cf8a) kept; Polymarket only; crypto/token and culture/entertainment stay in the registered population, with crypto, culture and everything-else slices beside the headline; contexts as registered, sports-candidate share reported; restart only if a crash happens before any statistic is computed, disclosed; the second collaborator reads the text if available before the freeze, otherwise it proceeds and this is disclosed; no waiting for a reader; the freeze commit is pushed and the stage-2 scorer checks HEAD equals origin. Rejected: rolled-forward pull dates; changing the ingest or builder filters; a 90% bound; siblings + hidden-event as primary; refitting v1.2; adding Kalshi to G3; dropping crypto or culture; removing sports candidates from contexts.

> D-59 (2026-12-06) Scope: crypto/token markets stay in TRAINING as ladder curriculum material but are not the primary use case; every evaluation (G3, Kalshi confirmation, prompt work) reports results with and without crypto. Culture/entertainment is in scope (geopolitics and culture use case). Scope is decided by use case, never by how well a method performs on a category. [Arjun's call; refines D-48. Prompt 6 drafted this as D-57; numbered D-59 here because D-57 is already used on kalshi-confirm (Kalshi exclusion list).]

> D-48 (2026-12-02) Scope: non-sports real-world events. Training, validation, G3 and any new data sources use non-sports events (politics, geopolitics, economics, policy, tech, science, weather/climate). Sports may appear only in a separately reported slice with a stated reason, never in headline numbers; every evaluation reports the sports share. Why: the use case is real-world forecasting for think-tank and finance work, not gambling-style markets; sports are about 70% of pm.db events and would dominate results. Consequences: the non-sports pool in pm.db is roughly 300 events, so new data must be non-sports (Kalshi scoping next; D-49 pending); non-sports events cluster, so curation caps each event's share and CIs stay event-clustered. [Measured 2026-12-02 with the registered rule `splits.is_sports`, eval/shrinkage/nonsports_check.json: sports = 7,276/10,550 pm.db markets (69%) and 621/987 events (63%); non-sports = 366 events, 314 with an eligible train-window task; train-v1 targets are 0% sports by construction.]

> D-46 (2026-12-02) Heuristic v1.2 (frozen d20cf8a: per-stratum logit shrink toward the train base rate; ladder 0.85/0.255, siblings 0.50/0.249, isolated 0.15/0.163, hidden-event 0.15/0.255) is the G3 H1 candidate. Its per-stratum scope supersedes the words "cross-event shrinkage" in D-45. Why: the pre-declared 1-SE rule chose it on train CV; cross-event-only options were 0.010 nats worse, outside 1 SE; partitions did not lose on any set. Stated limitation: v1.2 reads the task's stratum label, which a live unpriced question would not have; G3 claims are limited to labelled task files, and G4 live use needs a label-free rule. Rejected: re-scoping to cross-event only after seeing val (would be post-hoc).

> D-45 (2026-12-01) The December window is not spent on spec-space LLM arms. G3 candidates: (i) heuristic v1.2 = v1.1 plus a cross-event shrinkage chosen on train only; (ii) a learned model outside the spec language (matrix-completion spike), admitted only if its val gain is detectable by G3 per the power analysis. Once v1.2 is adopted it is the baseline for learned arms. G3 uses fixed-sequence testing at full alpha: H1 = v1.2 vs v1.1; only if H1 passes, H2 = learned arm vs v1.2. Pre-reg sized at least 3,200 tasks, event-balanced, primary analysis siblings + hidden-event where relevant. Supersedes the arm list in D-38/D-41. Why: the heuristic sits about +0.03 from the spec-language ceiling (two independent measurements); a single shrink toward 0.5 gains +0.07 to +0.13 descriptively. Rejected: residual-editor and swing arms for December; Holm split (cuts power the power doc says we cannot spare).

**How they apply here.**
- D-55 supersedes D-47. No train-only evidence for a learned arm had arrived at the stage-1 freeze, so **H2 is
  absent**. No H2 section is added.
- D-45 applies as amended by D-46 (v1.2's per-stratum scope), D-55 (H2 dropped) and D-58 (the overall mean is
  primary, which departs from D-45's "primary analysis siblings + hidden-event where relevant"). D-45's size of at
  least 3,200 tasks is the target (§4); a run under the fallback rule (§4.2) is below it.
- D-59: G3 reports its results with and without crypto (§6.1).
- D-48 (scope, §4.0), D-32 (splits and the masked non-sports builder), D-37 (val and dev are design sets) and D-3
  (strata) also apply.

## 2. Hypothesis (one primary, H1)

- **H1:** on the sealed December window, mean KL(v1.1) − mean KL(v1.2) > 0.
- **Per-task statistic:** d_i = KL(y_i ‖ p_i^v1.1) − KL(y_i ‖ p_i^v1.2). Positive means v1.2 is better.
  - KL is `forecaster.reward.kl`, the G1/G2 scorer's function: binary KL with p clipped to [1e-4, 1 − 1e-4].
  - y_i is the target's price at as_of + 7 days (`ForecastTask.truth`), as built by the registered builder.
- **Estimate:** the mean of d_i over **all** G3 tasks. The overall mean is the primary analysis; the strata and
  slices are secondary (§6).
- **CI:** 95% percentile interval from the event-clustered paired bootstrap, `gates.cluster_bootstrap`:
  - clusters are events (`m.series`, else the market id, as in `build_tasks.py`);
  - 2,000 draws, seed 0 (`gates.N_BOOT`, `gates.BOOT_SEED`).
- **Test:** the **lower bound of the 95% two-sided CI > 0**, which is a one-sided test at **α = 0.025**.
  **Masked mode only.**
- **Pass:** that lower bound is > 0. Otherwise H1 is reported as **not supported**, in the same place and with the
  same prominence as a pass.
- **What a pass means:** a pass is a **confirmed rules result**. It says a hand-specified shrinkage of the
  heuristic, chosen on train, beats the unshrunk heuristic on a sealed window, **for the population defined in §4
  and §5**. It is **not** a learned-model result, and it is not evidence for the learned parent (D-55). It holds only
  for labelled task files (D-46).

## 3. Arms

| Role | Arm | Definition |
|---|---|---|
| **Candidate** | heuristic v1.2 | `HeuristicPolicy("v1.2")`, exactly as frozen at `d20cf8a33ce44d8054dfcf5e9d55d4e84111d957`: the v1.1 spec wrapped as `ensemble([spec, prior b_s], [λ_s, 1 − λ_s])`, constants from `SHRINK_CONFIGS["v1.2"]` (table below). `shrinkage.py` and `policies.py` are checked byte-identical to that commit (the `scripts/shrinkage/freeze.py` guard). |
| **Baseline** | heuristic v1.1 | `HeuristicPolicy()` (default `version="v1.1"`, unchanged; exact reproduction tested). |
| Secondary (descriptive) | nearest | copy of the most similar context market (`kl_nearest` in the G1/G2 scorer). |
| Secondary (descriptive) | stratum base-rate constant | p = b_s, the frozen train base rate of the task's stratum (MC spike's M2c). |

| Stratum s | λ_s | b_s |
|---|---:|---:|
| ladder | 0.85 | 0.254768 |
| siblings | 0.50 | 0.249139 |
| isolated | 0.15 | 0.163064 |
| hidden-event | 0.15 | 0.254601 |

- **No learned arms** (D-55). No LLM is loaded.
- **v1.2 is kept as frozen** (`d20cf8a`). Nothing is refit on December data: λ_s and b_s stay the train-period
  constants.
- **Contexts as registered:** `build_context(k = 20)` through `forecaster.world.View`, as of each task's date, as in
  the G1/G2 scorer. Sports markets are not removed from contexts; their share is reported (§4.0).
- If the v1.1 spec fails to execute, both arms fall back to nearest for that task, identically (2 of 6,000 on
  train). The count is reported.

## 4. Population, window, tasks and size

**Venue:** Polymarket only.

**Window:** as-of times are 00:00 UTC each day from **2026-12-08 to 2026-12-24** inclusive. Truth = price at
**t + 7 d**, so the last truth date is **2026-12-31**. This mirrors the val/dev shape (as-of from the 8th, truth by
month end), which the supply estimate in `G3_POWER_AND_CROSS_EVENT.md` §1.2 assumes. §4.4 states which of these
dates a given pull time can fill.

**Population.** Masked market-days of non-sports (§4.0) Polymarket markets that the snapshot's ingest selects (§5.2)
and the builder finds eligible (§4.3). Both steps use information from after the as-of date. H1 is a statement about
this population, not about every market open at as-of.

### 4.0 Scope: non-sports real-world events only (D-48)

- **The G3 window is non-sports only.** Every G3 target market must satisfy `not splits.is_sports(m)`. That is the
  registered rule the train/val/dev task files were built with (`build_tasks.py`, `market_filter`).
- **The rule** (`src/implied/forecaster/splits.py`): a market is sports if **any of its Polymarket tags, or its
  category**, lower-cased, is in `splits.SPORTS`. That list is frozen at the stage-1 commit: sports, esports, games,
  soccer, the major leagues and tours, the World Cup, the Olympics, college sports, combat sports, motor racing,
  golf, cricket and the large esports titles (the exact strings are the ones in the file at that commit). Tags come
  first. A title-keyword audit (`SPORTS_TITLE` in `scripts/shrinkage/nonsports_check.py`) is run as a **check
  only**: it never adds or removes G3 tasks. The audit's match count among targets the rule kept is reported.
- **Crypto/token and culture/entertainment markets stay in the registered population.** They are reported as slices
  (§6.1).
- **No sports slice.** Sports never enter H1, any stratum table, any slice or any headline number.
- **The sports share is reported** for the window, from the same snapshot, before sampling:
  - eligible masked market-days and events, sports vs non-sports, overall and per pre-hiding stratum (the
    `g3_supply.eligible_by_stratum` count, run on both classes);
  - the share of G3 contexts (k = 20) with at least one sports candidate, and the share of tasks whose v1.1 spec uses
    a sports market as an input.
- **Train reference** (descriptive, `eval/shrinkage/nonsports_check.json` and `nonsports_context.json`; train only):
  - pm.db: sports = 7,276 / 10,550 markets (69.0%), 621 / 987 events (62.9%).
  - Train window, eligible masked market-days: sports 80,873 vs non-sports 186,387, so the sports share is **30.3%**
    (232 sports vs 314 non-sports events). By pre-hiding stratum: siblings 43.2%, ladder 15.8%, isolated 1.7%.
  - Train tasks (6,000; 314 events): **0% sports** under the registered rule, as built, in every stratum. The title
    audit found 0 more targets, and 0 of the 3,274 pm.db markets the rule calls non-sports match its keywords. The
    audit's recall on markets the rule calls sports is only 62%, so it is a weak check, not proof.
  - Sports as inputs: 5.2% of train contexts contain a sports candidate (1.5% of candidate slots). v1.1 uses one in
    **33 / 6,000 tasks (0.55%)**: isolated 13, hidden-event 20, ladder 0, siblings 0. The 10 inspected are spurious
    text matches, for example "Will Drake be the top artist for 2026?" ← "Will Drake Maye win the 2026 NFL MVP?".
  - **v1.2 holds on non-sports train.** Because train is 100% non-sports under the rule, the non-sports result is the
    registered OOF result: v1.2 − v1.1 = **+0.079 [+0.064, +0.094]** (6,000 tasks, 314 events). Excluding crypto and
    culture too: +0.077 [+0.059, +0.096] (4,476 tasks, 251 events). The stratum base rates on non-sports train equal
    the frozen ones (same tasks); without crypto/culture they move by at most 0.034 (ladder 0.221 vs 0.255).

### 4.1 Minimum N (train only)

Script `scripts/shrinkage/g3_min_n.py` → `eval/shrinkage/g3_min_n.json`. It reads only the train table, uses no val,
dev or December data, and does not open `pm.db`.

- d = KL(v1.1) − KL(v1.2) per train task, with **v1.2 out-of-fold**: the chosen option refit inside each of the 5
  event-grouped folds (seed 0). Mean +0.0787, which matches `train_cv.json` exactly.
- **Train OOF dispersion:** n 6,000; 314 events; m_eff 29.3; **SD of d 0.332**; design effect 3.00;
  **ρ_boot 0.071**. The ANOVA ICC is 0.171 [p10 0.127, p90 0.216].
- **Projection** (the power doc's method): half-width = 1.96 · SD / √N · √(1 + (m_eff − 1) ρ), and
  MDE = 2.8016 · half-width / 1.96, which is the 95% lower bound > 0 at 80% power. The threshold is **1.13 × MDE**.
  Event-balanced sampling over E events gives m_eff ≈ N / E.
- **Closed form** (for N ≥ E): 1.13 × MDE < 0.07 ⇔ N > (1 − ρ) / (c − ρ / E), with
  c = (0.07 / (1.13 · 2.8016 · SD))². This is reachable only if the large-N limit 1.13 · 2.8016 · SD · √(ρ / E) is
  below 0.07. When N < E, the draw uses N events with one task each (m_eff = 1).
- **Worked example** (E = 237, N = 228): the draw is 228 events × 1 task, so m_eff = 1, and
  half-width = 1.96 × 0.332 / √228 ≈ 0.0431. Then × 2.8016 / 1.96 = 0.0616, and × 1.13 = 0.0696 < 0.07. At N = 224,
  the threshold is 0.0702.

| Events E | Min N, train ρ_boot | Min N, train ICC p90 | Min N, val SD/ρ (sensitivity) | Min N, dev SD/ρ (sensitivity) | Limit as N → ∞, train ρ_boot / ICC p90 |
|---:|---:|---:|---:|---:|---|
| 237 | **228** | 228 | 284 | 404 | 0.018 / 0.032 |
| 200 | 232 | 244 | 312 | 420 | 0.020 / 0.035 |
| 150 | 240 | 272 | 380 | 480 | 0.023 / 0.040 |
| 120 | 244 | 308 | 480 | 560 | 0.026 / 0.045 |
| 100 | 252 | 356 | 696 | 672 | 0.028 / 0.049 |

(Val: SD 0.356, ρ_boot 0.281. Dev: SD 0.417, ρ_boot 0.153. Both come from `valdev_report.json`. They are design
sets, used here only as a sensitivity, not to choose anything.)

**1.13 × MDE at 237 events, event-balanced:**

| N | Train, ρ_boot | Train, ICC p90 | Val SD/ρ | Dev SD/ρ |
|---:|---:|---:|---:|---:|
| 800 | 0.040 | 0.046 | 0.052 | 0.055 |
| 1,600 | 0.031 | 0.039 | 0.046 | 0.045 |
| 3,200 | **0.026** | 0.036 | 0.042 | 0.040 |

**Reading.**
- **The primary minimum is N = 228** (train OOF, ρ_boot, 237 events).
- In every scenario down to 100 events, the minimum is **≤ 696**.
- At 3,200 the design detects a true gain of 0.026–0.042, against train / val / dev gains of 0.079 / 0.103 / 0.130.
- These use the 95% lower bound, which is the registered test (§2).
- **Caveats:**
  - The 1.13 factor was measured on SFT-arm d at 800 and 3,200 tasks, not on v1.2 d.
  - The normal approximation is weak near N ≈ 230, where there is about 1 task per event.
  - Within-event correlation grows with tasks per event (same-market pairs), so ρ_boot is the optimistic central
    value.

### 4.2 Fallback rule if supply is lower

1. Build event-balanced with **equal strata: q = min(800, the smallest stratum's supply)**, so N = 4q.
2. **Run H1 only if N ≥ 800 and E ≥ 100.** 800 is the largest minimum N across every scenario in §4.1 (≤ 696),
   rounded up to the val/dev size at which the 1.13 factor was checked.
3. If N < 800 or E < 100, **H1 is not run**. The window is not spent, a "not run" row goes into `eval/TEST_LOG.md`,
   and a new decision is needed. No other month is used to top up.
4. Under the fallback, the statistic, arms, pass rule and reporting are unchanged. N, E and the per-stratum counts
   are reported.

### 4.3 Builder and sampling

**Builder.** The registered D-32 builder (`scripts/train_v1/build_tasks.py` → `TaskBuilder.build`) with the same
filters:
- non-sports universe (`splits.is_sports`, §4.0); masked mode only;
- horizon 7 days; minimum target history 0 days; margin 3 days; price band [0.03, 0.97];
- hide-event fraction 0.25; equal strata quota (ladder, siblings, isolated, hidden-event); `whole_days=True`;
- the same event key and the same new-event rule (`event_first_listing`).

**Eligibility rules inherited unchanged** (`forecaster/tasks.py`):
- a market's last as-of is the last whole day at or before min(its last stored price, its `close_time`) − 10 days
  (7-day horizon + 3-day margin), and no later than 2026-12-24. A market that stops trading early therefore loses
  earlier as-ofs;
- the price at as_of must be in the band, and a price at as_of + 7 d (at most 2 days old) must exist.

Both rules use information from after the as-of date. They match train, val and dev.

**Differences from the registered D-32 builder** (built in stage 2):
1. **New split.** `Split("g3", "2026-12-08", "2026-12-31", seed=404)`; builder seed **4040** (10 × split seed, as in
   `build_tasks.py`). `TASK_DATE_LIMIT` (now `2026-11-01`, exclusive) and `check_splits` must admit it, while every
   train-v1 check stays as it is.
2. **Event-balanced sampling: seeded round-robin over events within each stratum.** Visit the stratum's eligible
   events in a seeded random order and draw one unused eligible market-day from each, uniformly; repeat in rounds
   until the stratum's quota is met or its supply runs out. This caps the tasks per event (lower m_eff) and changes
   the estimand toward per-event weighting (`G3_POWER_AND_CROSS_EVENT.md` §1.5 item 3). Stratum assignment,
   including whole-event hiding at fraction 0.25, is unchanged.
3. **Size.** 3,200 tasks (800 per stratum) instead of 800, subject to §4.2.
4. **Store.** The new snapshot file (§5) instead of `pm.db`.

**Target size.** 3,200 tasks, 800 per stratum. Expected supply for a val/dev-shaped month is about 10–12k eligible
market-days and about 240 events. The dev-window builder filled 3,200 with 237 events, and isolated runs out at
about 1,200 tasks (`G3_POWER_AND_CROSS_EVENT.md` §1.2). December itself is unmeasured, and that estimate was measured
on `pm.db`, whose pull covered a longer closed-event range than the December pull (§9).

### 4.4 What the pull time does to the last as-of dates

This follows from the inherited eligibility rule (§4.3); it is stated here so that it is not a surprise.
- A market can contribute as-of 2026-12-24 only if both its `close_time` and its last stored price are at or after
  2027-01-03 00:00 UTC.
- A stored price cannot be later than the pull. A pull run before 2027-01-03 00:00 UTC therefore gives no task at
  as-of 12-24; one run during 2027-01-02 ends the as-of range at 12-23.
- The pull rule is "on or after 2027-01-02 UTC" (§5.1). The pull's UTC start and end times and the realised as-of
  range of the task file are reported. The window and the eligibility rule are not changed to make up a missing date.

## 5. Data: a new snapshot (pm.db is never modified)

The December window needs prices that `pm.db` (`data-2026-11-13`) does not have. They are pulled into a **new file**
outside the checkout.

### 5.1 Commands, timing and custody

- **December pull (registered command)**, run with working directory `E:\priced-in-pc`, so the file is
  `E:\priced-in-pc\pm-2027-01.db`:

  ```
  implied forecaster ingest --db pm-2027-01.db --closed-from 2026-12-08 --closed-to 2027-01-02 --events 700 --active-events 300 --min-volume 20000
  ```

- **The `pm.db` command is RECONSTRUCTED, not proven.** No log of that run was found.

  ```
  implied forecaster ingest --db pm.db --closed-from 2026-06-01 --closed-to 2026-11-11 --events 700 --active-events 300 --min-volume 20000
  ```

  These are the CLI defaults. Consistent evidence: `pm.db` holds 10,798 markets in 1,000 event slugs (700 + 300),
  the minimum market volume is 20,015, and no event has more than 25 markets (read-only query, 2026-12-06);
  `docs/claude_project/PROJECT_CONTEXT.md` describes the same settings. The December command keeps the other options
  and changes only the file name and the closed-date range (December only).
- **Code path:** `implied forecaster ingest` (`forecaster/cli.py`) → `data/ingest.py` →
  `data/sources/polymarket.py`. `ingest.py` (git blob `d1f14d3365c7e87e0d50fbca6ca3473b0227c169`) and `polymarket.py`
  (git blob `a342d964a4db7e6c3b030305665838e871fc0d0d`) are unchanged since the repository's baseline commit
  (`d54848c`, 2026-11-28), which is later than the `pm.db` ingest. `data/sources/base.py` (gzip decoding of
  responses) and `data/store.py` (a read-only mode) changed after the baseline. The pull uses the ingest code
  unchanged from the stage-1 commit.
- **Timing:** only after the stage-1 and stage-2 freezes (§8), and **on or after 2027-01-02 UTC** (see §4.4).
- **Holder:** Arjun.
- **Hash first:** the new file's SHA-256 is recorded in a commit and in `eval/TEST_LOG.md` **before any task is built
  from it**. The builder and scorer refuse any other hash.
- **Seal:** a second person seals the hash if the collaborator agrees. Otherwise the report says the snapshot was
  **not sealed**.
- **`pm.db` is never opened for writing, overwritten, moved or used as the target of the pull.** Its SHA-256
  (`1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5`) is checked before and after the pull.
- The pull script refuses if the target path equals `pm.db` or already exists. If a pull crashes, no statistic
  exists yet, so §8.3 allows a restart: the partial file is moved aside and kept, the same command starts again into
  an empty target (never resumed or merged), and the restart is disclosed.
- **The new file is used only to build and score the G3 tasks.** It is not used to refit λ or b, retrain anything,
  or rebuild train, val or dev.

### 5.2 What the ingest selects (kept as it is; it uses information from after the window)

- **Two passes.** (i) Closed events whose end date lies between `--closed-from` and `--closed-to` (both at
  00:00 UTC), up to `--events` = 700, taken in descending order of event volume. (ii) Events not closed, with no date
  filter, up to `--active-events` = 300, in the same order.
- **Within an event, at most the 25 markets with the highest volume.** Non-binary markets are then dropped, and a
  market is kept only if its **volume is at least $20,000** and it has a YES token id.
- **All of these volumes are the values reported at pull time.** They include trading during and after each task's
  as-of and truth dates. Which events and markets are in the snapshot therefore depends on what happened during and
  after the window.
- Daily price histories are fetched for the kept markets. A market whose price fetch fails stays without prices and
  yields no task. The number of failures is reported; the command is not re-run to fill them in.
- **This behaviour is kept** because it matches how train, val and dev were selected (as far as the reconstructed
  command shows). Together with the builder's eligibility rules (§4.3), it means the G3 population is conditioned on
  pull-time volume and on a market lasting long enough after as-of. Both arms are scored on identical tasks, so the
  comparison is paired; what the selection affects is the population the result is about.
- No further filter on volume, closure or outcome is added after the ingest. The only other selection is the
  non-sports universe and the builder (§4).

## 6. Reporting

**Primary:** H1 (§2), overall.

**Strata (descriptive; no multiplicity claim).** For each group, report Δ = KL(v1.1) − KL(v1.2) with the same
bootstrap, plus n and the number of events:
- ladder;
- siblings;
- isolated;
- hidden-event;
- siblings + hidden-event.

### 6.1 Slices fixed now: crypto, culture, everything else (and without crypto, D-59)

Reported beside the headline: **crypto**, **culture** and **everything else**, plus **all tasks without crypto**. Each
gets Δ with the same bootstrap, n, the number of events, its share of G3 tasks and events, and the mean KL of every
arm. All are descriptive; none changes H1. An empty slice is reported as n = 0.

**The rule** (the one that produced the train shares: `scripts/shrinkage/nonsports_check.py` at `cfe2b15`). It is
applied to the **target market** of each task:

```
tags(m)          = { str(t).lower() for t in (m.raw or {}).get("tags", []) } | { (m.category or "").lower() }
crypto(task)     = tags(target) intersects CRYPTO
culture(task)    = tags(target) intersects CULTURE
everything else  = not crypto(task) and not culture(task)
without crypto   = not crypto(task)

CRYPTO  = {"airdrops", "bitcoin", "crypto", "crypto culture", "crypto legal", "crypto prices", "dogecoin",
           "ethereum", "fdv", "hyperliquid", "lighter", "memecoins", "pre-market", "price milestone", "solana",
           "stablecoins", "token launch", "xrp"}
CULTURE = {"awards", "box office", "celebrities", "culture", "entertainment", "movies", "music", "pop culture",
           "the odyssey", "tv"}
```

- Matching is exact equality on a whole lower-cased label; no substring or title matching.
- `m.raw["tags"]` is what the ingest stores: the first six tag labels of the event. `m.category` is the market's own
  category, else the event's first substantive tag, lower-cased (`data/sources/polymarket.py`, `parse_event`).
- The crypto and culture flags are independent. A task with both counts in both slices (on train: 1,094 + 438 flagged
  against 1,524 tasks with either flag, so 8 tasks have both). The overlap count is reported.
- The lists are not extended after seeing December data, including for new December topics.

| Train slice (6,000 tasks, 314 events) | Tasks | Share of tasks | Events | v1.2 − v1.1, OOF |
|---|---:|---:|---:|---|
| crypto | 1,094 | 18.2% | 44 | +0.079 [+0.046, +0.112] |
| culture | 438 | 7.3% | 20 | not computed |
| everything else | 4,476 | 74.6% | 251 | +0.077 [+0.059, +0.096] |

(`eval/shrinkage/nonsports_check.json`. Crypto is 37.7% of train ladder tasks.)

### 6.2 Also descriptive

- Mean KL of every arm (v1.2, v1.1, nearest, base-rate constant), overall and by stratum.
- v1.2 vs nearest, v1.2 vs the base-rate constant, and v1.1 vs nearest, each with the same CI.
- New vs continuing events (new = first price on or after 2026-12-08). This is cohort-level, as D-35 requires.
- v1.1 spec kind: ladder, partition, copy within the event, cross-event copy.
- |logit q| decile 10, using the train edges frozen in `train_cv.json`.
- Reliability of v1.1 and v1.2 in the train bins.
- The count of fallbacks to nearest.
- Achieved N, E, m_eff per stratum, the realised as-of range, and the observed ρ_boot against the §4.1 projection.
- **Sports share (D-48, §4.0):** the window's sports share of eligible market-days and events (overall and per
  pre-hiding stratum), the title-audit match count among G3 targets, the **share of contexts with a sports
  candidate**, and the count of tasks whose v1.1 or v1.2 spec uses a sports input.
- **Disclosures:** the pull's UTC times and failed price fetches; whether the snapshot was sealed; whether the second
  collaborator read this text; any restart; any deviation or changed stage-1 rule.

## 7. Leakage and integrity controls (the guards)

- Prices are read only through `world.View`; `LeakError` is never caught. `Market.outcome` is not read.
- Truth is read only by the scorer, after both arms' predictions for all tasks are written.
- **No December data is read before the pull**, on any venue: no API call, price pull, snapshot file or task. Stage-2
  code is built and tested on synthetic or train data only.
- Hashes are checked in code:
  - `pm.db`;
  - the new snapshot;
  - the G3 task file;
  - `shrinkage.py` / `policies.py` against `d20cf8a`;
  - this file: the text outside the freeze block must be identical to the stage-1 commit, and that commit's copy must
    have the SHA-256 recorded in the freeze block.
- The scorer refuses to run unless all of these hold:
  - this file is committed with "Status: FINAL";
  - the freeze block names the stage-2 commit, that commit is an ancestor of HEAD, and the stage-2 code is unchanged
    since it;
  - **HEAD equals origin** (the freeze commits and everything after them are pushed);
  - the tracked tree is clean;
  - there is no earlier G3 execution row in `eval/TEST_LOG.md`, except as the restart rule (§8.3) allows. The
    registration record of the freeze in that file is not an execution row.

  It appends the TEST_LOG row before it parses any truth.

## 8. Freeze procedure (two stages, one look)

### 8.1 Stages

1. **Stage 1 (text).** Commit this text and push. A documentation-only follow-up commit records the stage-1 commit
   hash, **this file's SHA-256** at that commit, and the UTC time, in the freeze block and in `eval/TEST_LOG.md`;
   push.
2. **Stage 2 (code), before the pull.** Build and test everything in §13 on synthetic or train data only. No test
   opens December data; `pytest` stays green. Commit and push; write that commit's hash into the freeze block and
   `eval/TEST_LOG.md`.
3. **Pull**, on or after 2027-01-02 UTC (§5.1, §4.4), into the new file; record its SHA-256 in a commit.
4. **Build** the G3 tasks **once** and record the task file's SHA-256 and manifest (N, E, per-stratum counts, and
   whether the §4.2 fallback applies) before scoring.
5. **Score once.**

No second collaborator is waited for at either stage (§11).

### 8.2 Changes

- Between stage 1 and stage 2, a change to a stage-1 rule needs a new `DECISIONS.md` entry and is disclosed.
- After the stage-2 commit, no arm, constant, filter or statistic changes.

### 8.3 One look, and the only restart allowed

- **A restart is allowed only if a crash happens before any statistic is computed**, and it is disclosed in the
  report (and in `eval/TEST_LOG.md`). Otherwise there are **no re-runs**.
- A **statistic** here is any number that compares a prediction with a truth: a per-task KL or d_i, or any mean,
  interval or other comparison built from them. Supply counts, task counts and hash checks are not statistics.
- The scorer guard implements exactly this: before it computes the first such number it writes a durable
  "statistics started" marker for the run. If the marker exists, the scorer refuses to start again. If it does not,
  the run may be restarted with identical inputs (same code, snapshot hash and task-file hash); the crashed run's
  row stays in `eval/TEST_LOG.md`, is committed and pushed before the restart, and the restart gets its own row.
- **Any deviation is disclosed** in the report and in `eval/TEST_LOG.md`: a crash, a restart, a fallback, a supply
  shortfall, or a changed path or command.

## 9. Known risks

1. **December drift in base rates.** v1.2's anchors b_s are July 2025–August 2026 means.
   - Holiday-season listings could move December's target-price distribution.
   - On isolated and hidden-event, v1.2 is about 85% anchor (λ 0.15), so a shifted anchor hits there first.
   - The train gain was stable by quarter (+0.06 to +0.10) and val and dev agreed, but December is untested.
2. **Stratum label dependency (D-46).** v1.2 reads `ctx.task["stratum"]`, so it uses the fact that a hidden-event
   target has hidden siblings.
   - A pass holds for labelled task files only.
   - It is not a result for live unpriced questions. G4 needs a label-free rule.
3. **What H1 mostly measures.** On isolated and hidden-event, H1 largely tests "a stratum base rate beats a
   cross-event copy". The siblings gain is the least certain: dev's CI included 0. Ladder is about neutral.
4. **Event supply.** Events saturate near 240, whatever N is.
   - Under a shortfall, events can fall as well as tasks.
   - Event-balanced sampling changes the weighting relative to val/dev, so their numbers are not directly
     comparable.
5. **Selection that looks past as-of (§5.2, §4.3).** The ingest ranks and filters on volume at pull time, and the
   builder needs a market to last at least 10 days past as-of and to have a price at as_of + 7 d. Markets that were
   thin, died early or stopped being quoted are under-represented or absent. This matches train, val and dev, but the
   result does not extend to all markets open at as-of.
6. **A different pull shape.** The December pull's closed-event range is 2026-12-08 to 2027-01-02; the reconstructed
   `pm.db` range is 2026-06-01 to 2026-11-11. The 700 closed-event slots therefore reach further down the volume
   ranking, or are left partly unfilled, and each market has had less time after the window to gather volume. The
   event mix may differ from train, val and dev, and the supply estimate (§4.3) is an extrapolation.
7. **Retrospective snapshot.** Markets delisted before the pull are missing, as they were for `pm.db`. API behaviour
   may have changed since November, and the HTTP and store layers changed after the `pm.db` ingest (§5.1). The
   `pm.db` command itself is reconstructed.
8. **Last as-of dates (§4.4).** Depending on the pull time, the last day or days of the window may have no tasks.
9. **Scope classifier.** `splits.is_sports` reads tags and categories only. A sports market with no sports tag would
   enter G3. On train the title audit found none, but the audit's own recall is about 62%. Spurious sports inputs
   (§4.0) affect about 0.5% of tasks, identically for both arms' contexts. The slice rule (§6.1) has the same limit:
   it sees only tags and categories.
10. **Primary population.** D-45 named siblings + hidden-event as the primary analysis "where relevant"; here the
    overall mean is primary and the strata are secondary (D-58).
11. **Limited outside review.** No second collaborator had read this text at the stage-1 freeze, and the snapshot
    may end up unsealed. Both are disclosed.

## 10. Not in scope

- No learned arms.
- No H2 (D-55).
- No forecast or resolve modes.
- No sports in any headline, stratum or slice number (D-48); the sports share is reported (§4.0, §6.2).
- No Kalshi. G3 is Polymarket only.
- No use of the unopened November test window.

## 11. Second collaborator, and the stage-1 checklist

**The second collaborator reads this text if available before the freeze; if not, the freeze proceeds and this is
disclosed.** At the stage-1 freeze no read had been recorded; that is disclosed here and in the report. A read before
the stage-2 commit is noted in the freeze block.

Stage 1:
- [x] The draft's open questions are settled (§12) and recorded (D-55, D-58, D-59).
- [x] Header says FINAL — STAGE 1; draft status lines removed.
- [x] The December pull command and options are written in the file (§5.1).
- [x] No December data read.
- Commit, push, file hash and UTC time: see the freeze block.

## 12. The draft's questions, as settled (2026-12-06)

Decided by the architecture chat under Arjun's delegation; question 13 is Arjun's call.

| # | Question | Decision | Where |
|---|---|---|---|
| A | Selection after the window | Keep the ingest and builder behaviour; describe it as it is | §4.3, §5.2, §9 |
| B | Command name | `implied forecaster ingest` | §5.1 |
| C | Second reader | Reads if available before the freeze; otherwise proceed and disclose | §11 |
| D, 6 | Crash and restart | Restart only if the crash precedes any statistic; disclosed; the stage-2 guard implements it | §8.3 |
| 1 | α | 95% two-sided lower bound > 0 (one-sided α = 0.025) | §2 |
| 2 | Window | As-of 8–24 Dec 2026, truth at +7 d, last truth 31 Dec | §4 |
| 3 | Fallback floor | Run only if N ≥ 800 and E ≥ 100; equal strata, q = min(800, smallest stratum) | §4.2 |
| 4 | Event balance | Seeded round-robin over events within each stratum | §4.3 |
| 5 | Snapshot | Polymarket only; `pm.db` command recorded as reconstructed, not proven | §5.1 |
| 5b | December pull | Closed range 2026-12-08 to 2027-01-02; pull on or after 2027-01-02 UTC; holder Arjun; hash before any task; sealed by a second person if the collaborator agrees, else disclosed | §5.1 |
| 7 | Primary population | Overall mean primary; strata secondary; departs from D-45's wording | §2, D-58 |
| 8 | H2 | None | §1, D-55 |
| 9 | Push and review | No waiting for a reader; freeze commits pushed; scorer checks HEAD equals origin | §7, §8 |
| 10 | Seed | Split seed 404, builder seed 4040 | §4.3 |
| 11 | v1.2 constants | Keep frozen v1.2 (`d20cf8a`) | §3 |
| 12 | Data source | Polymarket only | §4 |
| 13 | Crypto and culture | Keep both in the population; report crypto, culture and everything-else slices | §6.1 |
| 14 | Sports inside contexts | Keep contexts as registered; report the share with a sports candidate | §3, §4.0, §6.2 |

## 13. Stage 2 checklist: code that must exist before the pull

All built and tested on synthetic or train data only.

- [ ] **G3 split:** `Split("g3", "2026-12-08", "2026-12-31", seed=404)`; `TASK_DATE_LIMIT` / `check_splits` admit it
      with every train-v1 check unchanged; the split is reserved, so no training or selection code can load it.
- [ ] **Event-balanced builder:** the §4.3 filters and eligibility rules, builder seed 4040, round-robin within
      strata, q and the run rule of §4.2; refuses a snapshot whose SHA-256 is not the recorded one; writes the task
      file and manifest (N, E, per-stratum counts, as-of range, fallback flag, seeds, hashes); builds once.
- [ ] **Builder dry run on the train window** with event-balanced sampling, expected N and E reported.
- [ ] **Supply and sports-share count** (eligible market-days and events, sports vs non-sports, per pre-hiding
      stratum) and the title audit, run before sampling.
- [ ] **Scorer:** the four arms; H1 with its CI and pass rule; the strata (§6); the slices with the §6.1 rule (a test
      reproduces the train counts: crypto 1,094, culture 438, everything else 4,476); everything in §6.2; predictions
      for all tasks written before any truth is read.
- [ ] **Guards:** every check in §7 (hashes, "Status: FINAL", text unchanged outside the freeze block, stage-2 commit,
      HEAD equals origin, clean tree, one execution row in TEST_LOG, row appended before truth is parsed); the
      "statistics started" marker and restart rule of §8.3; the "not run" row of §4.2.
- [ ] **Pull script:** runs the §5.1 command with the frozen checkout's code; ingest code unchanged from the stage-1
      commit; checks `pm.db`'s SHA-256 before and after; refuses a target that is `pm.db` or exists; refuses before
      2027-01-02 UTC; records UTC start and end, failed price fetches and the new file's SHA-256; handles a restart as
      in §5.1.
- [ ] **Details this text does not fix**, to be fixed in code and recorded in `DECISIONS.md` before any December data
      is read: how the 25% hidden-event draw forms the per-stratum pools under round-robin; the order of strata and
      use of the random generator; the form and location of the "statistics started" marker.
- [ ] Tests for all of the above; `pytest` green; `git status --porcelain` clean.
- [ ] Stage-2 commit pushed; its hash written into the freeze block and `eval/TEST_LOG.md`.

---

## Amendment 1 (stage 1, 2026-12-06, before any December data)

Rulings of the architecture chat under Arjun's delegation, recorded as D-61 (numbering) and D-62. The text above is
unchanged from the stage-1 commit (`8c3cb7d`) apart from the freeze block. **Where this amendment says it overrides,
it governs.** Reason: closing gaps found during the stage-1 freeze; before any December data.

### A1.1 Numbering

The scope entry quoted and cited above as **D-59 is D-61**: read every "D-59" above as D-61. Only its number and its
numbering note changed. D-59 on `kalshi-confirm` is a different, Kalshi decision.

### A1.2 Pull command and timing

**Overrides** the command and the "Timing" bullet of §5.1, the third bullet of §4.4, the date in §8.1 step 3, the
December range in §9 item 6, row 5b of §12 and the date in the pull-script item of §13.

- **Registered December pull command** (working directory `E:\priced-in-pc`):

  ```
  implied forecaster ingest --db pm-2027-01.db --closed-from 2026-12-08 --closed-to 2027-01-04 --events 700 --active-events 300 --min-volume 20000
  ```

- **Pull on or after 2027-01-04 00:00 UTC.** The pull script refuses earlier.
- Everything else in the command is unchanged, and so are the window (as-of 8–24 Dec, truth at +7 d), the
  eligibility rules and holder, hash and seal.
- **Why:** the pull must cover as-of 24 Dec. A market still needs its `close_time` and last stored price at or after
  2027-01-03 00:00 UTC to contribute that date (§4.4); this pull time can supply such a price. The pull's UTC times
  and the realised as-of range are still reported.
- The closed range now ends at the pull date, so no event with an end date up to 2027-01-04 00:00 UTC falls between
  the two passes. The limit of that statement, from the ingest's filters: an event already closed at pull time whose
  end date is later than 2027-01-04 00:00 UTC (closed ahead of its end date, or, if the pull runs after that instant,
  ending between it and the pull) is selected by neither pass.
- In the `pm.db` comparison of §9 item 6, the December closed range is 2026-12-08 to 2027-01-04.

### A1.3 Restart rule: confirmed

Confirms §8.3 and the restart sentence of §5.1:
- a "statistic" is any prediction-vs-truth number;
- a restart needs identical code and hashes: **no bug fix after stage 2**;
- a crashed pull restarts into an empty file; the partial file is kept; **both are disclosed**.

### A1.4 Details left to stage 2

**Overrides** the timing in the "details this text does not fix" item of §13. How the 25% hidden-event draw forms the
per-stratum pools under round-robin, the order of strata and use of the random generator, and the "statistics
started" marker are settled in stage 2. They **must be recorded in `DECISIONS.md` in the stage-2 commit, before any
December data is read.**

### A1.5 December data bar (D-49)

**Overrides** the "No December data is read before the pull, on any venue" sentence of §7.
- Stage 1 does **not** lift D-49's bar.
- No December data from either venue (Polymarket or Kalshi) is read until the **stage-2 code freeze is committed and
  pushed**. The bar lifts at that commit.
- Polymarket December data is read **only by the frozen pull** (A1.2).
- Stage-2 code is still built and tested on synthetic or train data only.

### A1.6 Supply figure

The figure of about 240 events (§4.3) is **an extrapolation** under the new closed range. It is kept and labelled as
such. The floor of §4.2 (run only if N ≥ 800 and E ≥ 100) protects the test.

### A1.7 Kept as they are

The `_DRAFT` file name (the header says FINAL), and the note in §5.1 that `data/sources/base.py` and `data/store.py`
changed after the `pm.db` ingest.

### A1.8 Reference copy for the guards

Appending this amendment is a change outside the freeze block. **This overrides** the statements near the top and in
§7 that compare this file with the stage-1 commit:
- the reference copy is the file at the **Amendment 1 commit**;
- the text outside the freeze block must be identical to that copy, and that copy must have the SHA-256 recorded for
  Amendment 1 in the freeze block;
- the ingest code is still the code at the stage-1 commit (§5.1).

### A1.9 Decisions (verbatim, `docs/claude_project/DECISIONS.md`)

> D-62 (2026-12-06) G3 Amendment 1 (stage 1, before any December data); supersedes D-58's December pull command and date. Pull timing: `implied forecaster ingest --db pm-2027-01.db --closed-from 2026-12-08 --closed-to 2027-01-04 --events 700 --active-events 300 --min-volume 20000`, on or after 2027-01-04 00:00 UTC, so that the pull covers as-of 24 Dec and the closed range ends at the pull date, leaving no gap between the two passes (the exact limit is stated in Amendment 1). Confirmed: a "statistic" is any prediction-vs-truth number; a restart needs identical code and hashes (no bug fix after stage 2); a crashed pull restarts into an empty file, the partial file is kept, and both are disclosed. Left to stage 2: how the hidden-event draw forms pools under round-robin, strata order and RNG use, and the "statistics started" marker; they must be recorded in DECISIONS in the stage-2 commit, before any December data is read. D-49: stage 1 does NOT lift the bar. No December data from either venue (Polymarket or Kalshi) is read until the stage-2 code freeze is committed and pushed; the bar lifts at that commit. Polymarket December data is read only by the frozen pull. Why: closing gaps found during the stage-1 freeze; before any December data. [Architecture chat under Arjun's delegation.]

> D-61 (2026-12-06) Scope: crypto/token markets stay in TRAINING as ladder curriculum material but are not the primary use case; every evaluation (G3, Kalshi confirmation, prompt work) reports results with and without crypto. Culture/entertainment is in scope (geopolitics and culture use case). Scope is decided by use case, never by how well a method performs on a category. [Arjun's call; refines D-48. Prompt 6 drafted this as D-57; first recorded on g3-prereg as D-59 (commit 8c3cb7d); renumbered D-61 because Kalshi work on kalshi-confirm uses D-57, D-59 and D-60.]
> Number registry at 6 Dec: D-54, D-56, D-57, D-59, D-60 on kalshi-confirm; D-55, D-58, D-61, D-62 on g3-prereg. Merge DECISIONS by hand, newest-first.
