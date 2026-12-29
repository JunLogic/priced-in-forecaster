# Results of rungs 1 to 3: before any training

**Tuning data: chooses between versions, proves nothing.** 213 questions (one per event) in 154 clusters, July and August 2026. The test was locked and unread when this was written; it was opened once on 24 December, see [the end](#the-one-look-at-the-test-24-december-2026-2032).
Written 23 December 2026 by B4. Rules: `TRAINING_PLAN.md` with amendments 4 and 5. Dataset `07ecc5af`, without headlines. 15 of the 30 looks are used.

## In short

- **Nothing here clearly beats saying 28% to every question.** 28% is how often the training questions ended YES, and that constant scores 0.200. The best method, a counting rule without a language model (B1), scores 0.186.
  The interval of that difference includes zero.
- **No untrained language model beats the counting rule.** The nearest is qwen3:8b when it reasons first (0.192).
- **The market is far ahead.** On the 140 questions that have a price, the price scores 0.107 and our best 0.186. That gap is clear: its whole interval is above zero for every method.
- **The small models are badly overconfident when they answer with one word.** The untrained 1.7B simply says yes to everything (Brier 0.709). The 4B says no to nearly everything, half the time with under 0.1%.
- Training will be compared with these numbers. Differences below about 0.02 are mostly noise on 213 questions.

The Brier score is the average squared error; lower is better, and always saying 50% scores 0.25. AUC says how well YES questions are ranked above NO questions: 0.5 is chance.
The 95% intervals resample whole clusters. They were not corrected for looking at many methods, and the best of several always looks a little better than it is.

## All 213 questions

| Run | Brier [95% interval] | Minus B1 [95% interval] | AUC | Calibration error | Average forecast | Look |
|---|---:|---:|---:|---:|---:|---:|
| always 0.28 | 0.200 [0.174, 0.226] | +0.014 [-0.013, +0.041] | 0.500 | | 0.28 | |
| B0 topic rate | 0.206 [0.178, 0.233] | +0.020 [-0.007, +0.047] | 0.551 | 0.070 | 0.28 | 2 |
| **B1 counting rule (the baseline)** | 0.186 [0.156, 0.218] |  | 0.680 | 0.099 | 0.30 | 3 |
| B2 logistic regression | 0.200 [0.174, 0.227] | +0.014 [-0.014, +0.044] | 0.653 | 0.133 | 0.35 | 4 |
| B3 boosted trees | 0.199 [0.171, 0.228] | +0.013 [-0.018, +0.045] | 0.662 | 0.095 | 0.34 | 5 |
| B4 logistic regression + question words | 0.203 [0.174, 0.232] | +0.017 [-0.016, +0.050] | 0.665 | 0.103 | 0.35 | 6 |
| U1 4B, yes/no, without the block and the rate | 0.311 [0.255, 0.367] | +0.125 [+0.075, +0.176] | 0.464 | 0.319 | 0.11 | 8 |
| U2 4B, yes/no | 0.274 [0.219, 0.331] | +0.088 [+0.041, +0.137] | 0.553 | 0.268 | 0.12 | 1 |
| U3 4B, reasons first | 0.206 [0.167, 0.246] | +0.020 [-0.012, +0.053] | 0.628 | 0.133 | 0.24 | 9 |
| U4 1.7B, yes/no | 0.709 [0.652, 0.765] | +0.523 [+0.445, +0.601] | 0.500 | 0.713 | 0.99 | 7 |
| U5 qwen3:8b, reasons first | 0.192 [0.164, 0.221] | +0.006 [-0.014, +0.026] | 0.621 | 0.104 | 0.32 | 10 |
| C2 = U2 calibrated | 0.197 [0.171, 0.224] | +0.011 [-0.014, +0.037] | 0.574 | 0.041 | 0.27 | 11 |
| C3 = U3 calibrated | 0.206 [0.181, 0.231] | +0.020 [-0.008, +0.049] | 0.627 | 0.140 | 0.38 | 12 |
| C4 = U4 calibrated | 0.204 [0.177, 0.230] | +0.018 [-0.009, +0.045] | 0.415 | 0.030 | 0.27 | 13 |
| C5 = U5 calibrated | 0.198 [0.179, 0.218] | +0.012 [-0.008, +0.032] | 0.621 | 0.128 | 0.38 | 14 |
| S stack of U2, U3, U4 and B1 | 0.195 [0.171, 0.220] | +0.009 [-0.012, +0.031] | 0.661 | 0.111 | 0.38 | 15 |

"Always 0.28" is a reference line, not one of the 30 looks: it was fixed by the training answers and is never a candidate.

## The 140 questions that also have a market price

| Forecast | Brier [95% interval] | Minus the market [95% interval] | Average distance from the price |
|---|---:|---:|---:|
| **the market's price** | 0.107 [0.075, 0.141] | | |
| B0 topic rate | 0.186 [0.155, 0.217] | +0.079 [+0.037, +0.120] | 0.27 |
| **B1 counting rule (the baseline)** | 0.187 [0.151, 0.223] | +0.080 [+0.037, +0.124] | 0.25 |
| B3 boosted trees | 0.189 [0.157, 0.221] | +0.082 [+0.039, +0.125] | 0.26 |
| B4 logistic regression + question words | 0.190 [0.159, 0.222] | +0.083 [+0.042, +0.124] | 0.25 |
| C4 = U4 calibrated | 0.191 [0.160, 0.221] | +0.084 [+0.043, +0.126] | 0.27 |
| B2 logistic regression | 0.192 [0.163, 0.223] | +0.086 [+0.047, +0.124] | 0.25 |
| C2 = U2 calibrated | 0.193 [0.162, 0.224] | +0.086 [+0.046, +0.127] | 0.26 |
| U5 qwen3:8b, reasons first | 0.194 [0.159, 0.230] | +0.087 [+0.045, +0.132] | 0.25 |
| S stack of U2, U3, U4 and B1 | 0.197 [0.167, 0.226] | +0.090 [+0.054, +0.125] | 0.25 |
| C5 = U5 calibrated | 0.200 [0.176, 0.225] | +0.093 [+0.057, +0.129] | 0.28 |
| C3 = U3 calibrated | 0.205 [0.174, 0.239] | +0.099 [+0.060, +0.136] | 0.26 |
| U3 4B, reasons first | 0.212 [0.163, 0.261] | +0.105 [+0.054, +0.157] | 0.23 |
| U2 4B, yes/no | 0.280 [0.213, 0.349] | +0.174 [+0.107, +0.240] | 0.29 |
| U1 4B, yes/no, without the block and the rate | 0.317 [0.248, 0.386] | +0.210 [+0.139, +0.282] | 0.35 |
| U4 1.7B, yes/no | 0.735 [0.670, 0.801] | +0.628 [+0.549, +0.707] | 0.68 |

The price was never shown to a model. This is a yardstick, not a test we could pass. The price is the last one stored before the question's date, sometimes a few days older.

## What the numbers mean

- **The block in plain words does no harm and perhaps helps.** Without it and the starting rate, the 4B scores 0.311 (U1); with them 0.274 (U2). The plan asked for an alarm if U1 were better. It is not.
- **Reasoning first helps the 4B:** 0.206 against 0.274, mostly because its answers are less extreme. Nearly every answer was readable (850 of 852), and no number made up more than 14% of them, so the copying fault is gone.
  Its reasons are often poor: in one answer it says that Trump is not president in July 2026.
- **U3 ranks well enough (AUC 0.628) for the GRPO run G1**, whose gate asks for 0.60.
- **Calibration repairs overconfidence, but adds no knowledge.** U2 goes from 0.274 to 0.197 and U4 from 0.709 to 0.204, both about the level of the constant.
- **Amendment 5 did not make the 1.7B's reference stronger.** The untrained 1.7B's unclipped answers rank the training questions slightly better than chance (AUC 0.566), but the tuning questions worse than chance (0.415, can be luck).
  So C4 (0.204) is no better than a constant. The repair was still right, because this could not be known before. A limit that stays: those answers take only 38 different values on 350 rows, because the model's
  scores are stored coarsely.
- **Calibration made the two reasoned models worse** (U3 0.2059 to C3 0.2062, U5 0.192 to C5 0.198). The plan fits them on the 300 latest training events. In those, 36% ended YES; in tuning 28%. So the calibrated forecasts are too high
  on average (0.38). The same bias is in the stack S. I have not changed the plan for this. It matters later: if a GRPO model becomes the candidate, its untrained opponent in P1 carries this bias, so the uncalibrated opponent must
  be shown next to it.

## Faults that were found on the way

- Calibrations first received clipped answers. Repaired before any calibration ran (amendment 5).
- In four or five training events from autumn 2025 the rules contain a number that Kalshi filled in after the row's date. It does not say how the question ended.
- 18 training rows (9 events, mostly elections of 4 November 2025) are dated after the vote, when the result was already public. The data was left as it is; no tuning or test election has this fault.
- 3 training rows (`KXECOWASBURKINA`) have a title that does not match the rules.

## Repeat it

    & E:\priced-in-pc\priced-in\.venv\Scripts\python.exe E:\priced-in-pc\priced-in-train\scripts\outcome_model\report.py --data E:\priced-in-pc\model_data\snapshots\07ecc5af

It reads the ledger `model_data\looks.jsonl` and the saved forecasts, and uses no look. Not yet here: rung 4 (training), GRPO, the headline arm and the average.

# Rungs 4 and 5: after training (added 23 December 2026, 16:05, Prompt 92)

**Still tuning data; the test is locked and unread.** 21 of the 30 looks are used. One seed each. All runs without headlines.

| Run | What it is | Brier [95% interval] | Minus B1 [95% interval] | AUC |
|---|---|---:|---:|---:|
| **B1 counting rule (the baseline)** | no language model | 0.186 [0.156, 0.218] | | 0.680 |
| T1 | 1.7B trained on outcomes, from nothing | 0.223 [0.191, 0.255] | +0.037 [-0.003, +0.077] | 0.640 |
| T2 | 1.7B, corrects the counting rule | 0.213 [0.175, 0.252] | +0.027 [+0.001, +0.053] | 0.681 |
| T3 | 4B, from nothing | 0.226 [0.189, 0.262] | +0.040 [-0.001, +0.080] | 0.650 |
| T4 | 4B, corrects the counting rule | 0.223 [0.188, 0.257] | +0.037 [+0.013, +0.060] | 0.675 |
| TX | control: like T2, but learned from shuffled answers | 0.222 [0.187, 0.259] | +0.036 [+0.009, +0.066] | 0.564 |
| G1 | 1.7B, reinforcement learning with a Brier reward (GRPO) | 0.231 | +0.045 [+0.016, +0.074] | 0.600 |

- **No trained model beats the counting rule. Three of the five are clearly worse than it on this data** (T2, T4, G1).
- **None beats a constant either.** Always saying 28% scores 0.200.
- **Training does teach something, but mostly what the untrained model got badly wrong:** the untrained 1.7B says yes to everything (0.709). Once that is repaired by a two-number calibration (0.204), training adds nothing we can see
  (T2 minus C4: +0.009 [-0.029, +0.048]).
- **The likely reason is overconfidence.** T2 ranks questions as well as the counting rule (AUC 0.681 against 0.680), but its probabilities are worse (calibration error 0.154 against 0.099). It took the rule's ranking and made it too extreme.
  We have not tested this explanation.
- The control TX does not improve on its start, as it should not: no sign of a leak.
- The gate for two more seeds of the best run said no, so those seeds were not trained. G2 (4B reinforcement learning) depends on U7, the untrained 1.7B with the same message, which is still in the queue.
- Still to come from the queue: the headline arm (HU, HT), the average A, T5, T6, U7 and perhaps G2.

## Added 20:25: the headline arm, the average, and the 4B with reinforcement learning (28 of 30 looks used)

| Run | What it is | Brier [95% interval] | Minus B1 [95% interval] | AUC |
|---|---|---:|---:|---:|
| **A** | average of B1, U5 (untrained 8B) and S; **holds no trained model** | 0.181 [0.154, 0.209] | -0.005 [-0.015, +0.005] | 0.678 |
| G2, seed 0 | 4B, reinforcement learning | 0.206 [0.171, 0.243] | +0.020 [-0.011, +0.053] | 0.621 |
| T6 | 4B, half outcome and half later price | 0.211 [0.178, 0.245] | +0.025 [+0.000, +0.050] | 0.659 |
| T5 | 4B, slower learning rate | 0.219 [0.185, 0.254] | +0.033 [+0.001, +0.066] | 0.666 |
| HT | like T2, with headlines | 0.234 [0.201, 0.267] | +0.048 [+0.021, +0.076] | 0.695 |
| U7 | untrained 1.7B, reasons first (opponent of G1) | 0.262 [0.230, 0.294] | +0.076 [+0.041, +0.112] | 0.567 |
| HU | untrained 1.7B with headlines | 0.709 [0.652, 0.765] | +0.523 [+0.445, +0.601] | 0.500 |

- **Reinforcement learning helped the small model** (0.262 untrained, 0.231 after; one seed). That opened the gate for G2.
- **It did nothing for the 4B:** G2 minus the same model untrained (U3) is +0.000 [-0.010, +0.012].
- **Headlines did not help:** HT minus T2 is +0.022 [-0.010, +0.053]. Few questions had useful ones (27% of the tuning rows had any).
- The average A is the best number so far, but not clearly better than B1. Every part of it is untrained or a formula, so it cannot be the candidate of section 7.
- **What this means for the test:** G2 is the only trained configuration that gets three seeds (seeds 1 and 2 are running), so by the rule it becomes the candidate. On tuning it is level with its untrained self.
  Expect P1 to fail. The look is still worth taking, once, because a clear "no" on unseen questions is a result.

## Added 23 Dec, 22:36: G2, seed 1 (29 of 30 looks used)

| Run | What it is | Brier | Minus B1 [95% interval] | Minus U3, the same model untrained [95% interval] | AUC |
|---|---|---:|---:|---:|---:|
| G2, seed 1 | 4B, reinforcement learning | 0.207 | +0.021 [-0.011, +0.055] | +0.001 [-0.008, +0.009] | 0.629 |

The second seed repeats the first (0.206, and +0.000 [-0.010, +0.012] against U3). On tuning, this training leaves the 4B where it was. The last look belongs to seed 2, in the queue tonight.

## Added 24 Dec, 01:35: G2, seed 2, and the three seeds together (30 of 30 looks used)

| Run | Brier | Minus B1 [95% interval] | Minus U3, the same model untrained [95% interval] | AUC |
|---|---:|---:|---:|---:|
| G2, seed 2 | 0.202 | +0.016 [-0.016, +0.048] | -0.004 [-0.013, +0.004] | 0.634 |
| **G2, mean of three seeds** | 0.205 | +0.019 [-0.012, +0.051] | **-0.001 [-0.009, +0.007]** | |

- **Three runs, one answer: this training leaves the 4B where it was.** The seeds score 0.206, 0.207 and 0.202, the untrained model 0.206.
- Against C3, the reference that section 7 fixes for the test, the mean is -0.001 [-0.017, +0.016].
- **G2 is the candidate** by section 7: the only trained configuration with three seeds. The average A (0.181) holds no trained model and cannot be it.
- All 30 looks are used. The tuning data is closed for new models.

Repeat: `scripts/outcome_model/seeds.py --data E:\priced-in-pc\model_data\snapshots\07ecc5af`

# The one look at the test (24 December 2026, 20:32)

**Training did not show an improvement on unseen questions.** 460 questions, one per event, in 309 clusters, with deadlines from 9 September to 30 November 2026. Rules: section 7 of `TRAINING_PLAN.md`, amendments 6 and 7, `TEST_FREEZE.md`;
reviewed CLEAR before the look (`docs/reviews/REVIEW_test_freeze.md`). The command ran once and ended normally. Full output: `TEST_RESULT.json`. No second look will be taken.

**The sentence that the plan fixed (section 12):** with 875 training events, we could not show that training on outcomes helped. We could only have detected an improvement of about 0.017 (amendment 3: 0.015 to 0.025). The questions are
US-heavy Kalshi questions, 31 of the 460 are about world affairs, the model never saw the market's price, and one test period is one test period.

| Question | Difference in Brier score [95% interval] | Verdict |
|---|---:|---|
| **P1, does training help?** G2 (three seeds) minus C3, the same model untrained with a two-number calibration | **+0.010 [-0.002, +0.023]** | **does not hold.** The seeds: +0.005, +0.010, +0.015, all on the wrong side |
| P2, does the model add to the baseline? G2 minus B1 | -0.007 [-0.026, +0.012] | not tested, because P1 does not hold; description only |
| Beside P1: G2 minus U3, the same model untrained, without calibration | -0.002 [-0.007, +0.004] | description: training left the forecasts where they were |

| Forecaster, all description only | Brier on the test | On the tuning questions |
|---|---:|---:|
| B2, logistic regression on a few features, no language model | 0.195 | 0.200 |
| U5, untrained 8B | 0.211 | 0.192 |
| Constant, 28% for every question | 0.218 | 0.200 |
| C3, untrained 4B with calibration (P1's reference) | 0.219 | 0.206 |
| **G2, trained 4B, mean of three seeds** (0.224, 0.229, 0.233) | **0.229** | 0.205 |
| U3, untrained 4B | 0.231 | 0.206 |
| B1, the counting rule (P2's reference) | 0.236 | 0.186 |
| Market price, on the 274 questions that have one | 0.109 | 0.107 (140 questions) |

- **The baseline that led on tuning fell back.** B1 was the best of all single methods there (0.186) and is behind a constant here (0.236 against 0.218; constant minus B1: -0.018 [-0.037, +0.001]). So the sentence "nothing beats the counting rule"
  belongs to the tuning questions only. We picked the best of several there, and such a pick is usually flattered; the later months may also differ. We have not tested which it is.
- **The formulas fitted on training rows did best here** (B2 to B4: 0.195 to 0.199, each lower than B1 with an interval clear of zero). They are three of about twenty numbers printed without a correction, so this is an idea for a new test, not a result.
- On the 274 questions with a price, G2 scores 0.224 and the market 0.109. On the 194 with a price between 5% and 95%, G2 is worse than C3 (+0.036 [+0.015, +0.058]); a planned check, description only.
- Grouping by series does not change either verdict (`series_changes_the_verdict`: false). Without elections P1 is +0.008 [-0.005, +0.021]; by calendar week (13 groups only) +0.010 [-0.007, +0.040].
- Most methods score 0.01 to 0.04 worse here than on the tuning questions, and B1 0.05 worse. B2 to B4 kept their scores. The share of yes is higher (32% against 28%).

**Not done, as the review noted:** two of the planned descriptive checks of section 7, "all rows" (only the official 460 have forecasts) and "with and without headlines" as a difference (HT 0.269 against T2 0.243 is all we have).
**Checked after the look:** the file of market prices has the hash of the manifest (`9e3ba536`), which the scorer does not check by itself.

## Why did training not help? The study inside the training months (24 December, exploratory)

Rules: amendments 6 and 7 of `TRAINING_PLAN.md`, fixed before the first run. 33 runs, three seeds for each setting, on two later blocks of the training months: 384 events in 268 clusters. It never touched tuning or the test. All numbers: `STUDY_RESULT.json`. The counting rule
scores 0.205 here. The fourth column shows how much of the model's correction to the rule was deserved: 1 = all of it, 0 = nothing.

| Setting | Brier | Minus the counting rule | Part of the correction that was deserved | Minus the rule, corrections halved |
|---|---:|---:|---:|---:|
| M17, 1.7B on top of the counting rule | 0.239 | +0.034 [+0.015, +0.052] | 0.05 [-0.15, 0.28] | +0.007 [-0.003, +0.017] |
| M17e1, the same with one pass | 0.234 | +0.028 [+0.014, +0.042] | -0.02 [-0.31, 0.33] | +0.010 [+0.002, +0.018] |
| M17lr, the same with a lower learning rate | 0.247 | +0.041 [+0.022, +0.059] | 0.07 [-0.14, 0.33] | +0.011 [+0.002, +0.020] |
| M4, 4B on top of the counting rule | 0.266 | +0.061 [+0.034, +0.085] | 0.11 [-0.06, 0.29] | +0.015 [+0.000, +0.029] |
| N17, 1.7B from nothing | 0.233 | +0.028 [+0.001, +0.052] | no correction |  |

1. **Does reading the question add to the rule? No sign of it.** All five settings are worse than the rule, with intervals above zero; four of them started from it.
2. **Is it only overconfidence? It does not look like it.** An overconfident model would have a factor between 0 and 1, and halving its corrections would help. Here the factors are close to 0 with wide intervals, and even halved corrections do not beat the rule.
   As far as we can see, the corrections were mostly noise. Gentler training (one pass, lower learning rate) did not change that.
3. **Would more events help? No clear sign.** On block 2, with 73, 146, 292 and 583 events: 0.198, 0.194, 0.223, 0.219 on top of the rule (0.183), and 0.225, 0.212, 0.219, 0.210 from nothing.
   The step from half to all is -0.004 [-0.035, +0.028] and -0.009 [-0.029, +0.014]: not clearly "still falling". At equal training steps, all events once against half of them twice, it is -0.023 [-0.050, +0.004]: it leans towards more events, and the interval contains zero.

**What it suggests:** more of the same training would probably not have saved it. The question's text alone gives a small model little that the counts do not already hold. New information (news, prices of related markets) or a better start (the formula below) is the more promising way.
**Limits:** training months only, several comparisons, found after the ladder was known, only up to 583 events. It proves nothing about the test.

## After the look: was the counting rule lucky on the tuning questions? (24 December, exploratory)

`scripts/outcome_model/formulas_in_training.py`: the simple methods on the two forward blocks inside the training months (384 events, 268 clusters). Training rows only; no look at tuning, nothing of the test. Thought of after the test result.

| Method | Training months, forward | Tuning (July, August) | Test (September to November) |
|---|---:|---:|---:|
| B1, counting rule | 0.205 | **0.186** | 0.236 |
| B2, logistic regression on features | 0.191 | 0.200 | **0.195** |
| B3, boosted trees | 0.194 | 0.199 | 0.197 |
| B4, B2 plus the question's words | **0.188** | 0.203 | 0.199 |
| Topic's rate (B0) | 0.219 | 0.206 | 0.215 |
| Constant | 0.235 | 0.200 | 0.218 |

- B2 minus B1 is -0.014 [-0.036, +0.007] in the training months: the same direction as in the test (-0.041 [-0.064, -0.017]), and the interval contains zero. In both blocks the formulas are ahead.
- So the fitted formulas are steady at 0.19 to 0.20 in all three periods, and the counting rule jumps from 0.186 to 0.236. It looks as if tuning was the odd one out (there B2 minus B1 was +0.014 [-0.014, +0.044], so the periods do not clearly disagree), and the plan's rule "best on tuning becomes the baseline" picked it.
- **What to try next** (an idea, to be frozen before any run): use the formula as the starting point, for a trained model and for `/forecast`, and test it on questions that are settled after 1 December 2026. The test months are used up.
