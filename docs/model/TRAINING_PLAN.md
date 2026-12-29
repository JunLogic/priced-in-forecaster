# Training a small model on real outcomes: the plan, fixed before any training

Version 1, 23 December 2026 (Prompt 90, item B1). **The commit that adds this file is the freeze.** Nothing had been built or
trained when it was written, and no test outcome had been looked at. Any later change goes in section 14 with its time and reason.
Status of everything here: a plan. Not implemented, not tested. The data it needs is specified in `DATASET_SPEC.md`.

## One page for Arjun

**The question.** Take a small language model that runs on this PC. Show it about 1,300 real yes/no questions that have already been
settled, together with only what was known at the time. Does it become a better forecaster than it was before? And is it better than a
simple formula that contains no language model at all?

**How we score.** If a forecast says 0.7 and the answer is yes (1), the error is (0.7 - 1)² = 0.09. If the answer is no (0), it is
0.7² = 0.49. The average over many questions is the *Brier score*. Lower is better, and always saying 0.5 scores 0.25.

**Three piles of questions, in time order.**
- *Training* (September 2025 to June 2026): the model learns from these.
- *Tuning* (July and August 2026): we use these to choose between versions.
- *Test* (September to November 2026): locked away and looked at **once**, at the end.

The model's weights were uploaded in 2025, before every one of these answers existed. It cannot be remembering them.

**What counts as success.** Two tests, in this order:
1. The trained model beats the same model untrained. If this fails, training did not help.
2. The trained model beats the simple formula. If this fails, our model adds nothing that a page of arithmetic doesn't already give you.

"Beats" means that the whole 95% interval for the difference lies on the good side of zero. It is not enough for the average to look better.

**What can we see with this much data?** The test pile holds about 640 separate events, and many of them are related. We can probably
detect an improvement of about 0.015 in the first test and 0.010 in the second. A smaller improvement could be real and we would miss it.
That's a limit of the data, and more computing would not fix it.

**What I expect.** Test 1 has perhaps a 60% chance and test 2 perhaps 15 to 20%. These are my guesses, not measurements. The closest
published study is almost our setting. Its model did improve with training, but it never beat a simple formula. A careful "it learned
something, but the formula is just as good" is therefore the most likely result, and it would be worth publishing.

**Two limits to know about now.** The tuning and test months hold no usable world-affairs questions, so this cannot tell us whether the
model is good at them. And the market's own price is never shown to the model. We will report how far away the market is, and we will
not claim to beat it.

## 1. What the literature says, checked

"Full text" means I checked the claim in the paper itself on 23 December. No claim used here rests on an abstract alone. I searched the long
papers for the numbers below and did not read every page of them.

| Claim in the worklist | Checked | What I found |
|---|---|---|
| Srikanth, SSRN 7693362: Llama 3.2 3B, GRPO, 1,391 resolved Kalshi questions | **Full text**, from the author's repository (SSRN refuses automated reading) | Confirmed. All are scheduled US economic releases |
| Raw numbers gave AUC 0.52; a block written by code raised it to 0.76 before training | **Full text** | Confirmed, on 410 validation questions. An ablation credits two lines: the YES condition in plain words, and how many recent results would have resolved YES |
| RL then helped on later questions, Brier -0.025 [-0.034, -0.016], standard-deviation division off | **Full text** | Confirmed: 479 test questions, but only 13 announcement clusters. AUC +0.033 [+0.018, +0.054]. With the division on, all three seeds collapsed to answers of exactly 0 or 1 |
| *Missing from the worklist* | **Full text** | **A plain counting rule over the same numbers had AUC 0.85, above the model's 0.76. The trained model did not beat logistic regression** (+0.010 [-0.014, +0.029] Brier on test) and trailed boosted trees on validation. The market was far ahead (0.062 against 0.170, validation) |
| arXiv 2608.28482: no standard-deviation scaling, no KL penalty | **Full text** | Confirmed (Dr. GRPO), on a 120B model with 7,076 training questions |
| Same paper: Brier and log rewards behave differently | **Full text** | Confirmed, but the gaps are small: Brier 0.1648 against 0.1653; AUC 0.751 against 0.741; calibration error 0.057 against 0.043. The untrained model had 0.186. The authors call the small gaps seed-sensitive |
| arXiv 2512.25070 (OpenForecaster) | **Full text** | Qwen3 8B, GRPO without the standard-deviation division, about 52,000 questions made from news, five retrieved news chunks (more did not help). A Brier-only reward made 40% of answers "Unknown". Their questions have free-form answers, so that problem does not carry over directly |
| arXiv 2601.06336 (Future-as-Label) | **Full text** (the results table came out of the PDF misaligned; I matched its rows to the abstract's 27%) | Qwen3-32B, 5,120 training examples, log-score reward: Brier 0.247 to 0.179, 27% better than untrained. 32B is far larger than ours |
| arXiv 2605.27668 (calibrators) | **Full text** | A small language model (1B) with a small head, trained by plain supervised learning on outcomes, was slightly better than Platt and isotonic calibration of the same forecast (0.125 against 0.129 and 0.128 on Claude Sonnet 4's forecasts). It also beat the two RL-trained forecasters above, but with a much larger model's forecast as its input. Isotonic was unstable. It needs an initial forecast as input: without one, Brier went from 0.126 to 0.140 |
| **New, found today:** arXiv 2612.33534 (20 Dec 2026) | **Full text** | Closest to our model. Qwen3-4B-Instruct-2507, 1,736 Polymarket questions, Dr. GRPO, Brier reward: 0.1316 to 0.1159 (-0.0157, 90% interval [-0.0236, -0.0081]) and level with the market price. **But its prompts contained the market's price history.** With the prices removed, the trained 1.7B scored 0.247, worse than always saying the base rate (0.210). The authors note that these models were not retrained without prices |

What this changes for us:
1. **Hide the question's own price.** Otherwise training mostly teaches the model to copy it.
2. **Build the plain-words block first.** It is the cheapest large gain anyone has reported.
3. **Expect the no-language-model formula to be hard to beat.** It is the real opponent.
4. **Supervised training with a probability head comes before GRPO.** The outcome gives an exact gradient there, where GRPO estimates
   one from four samples. Small calibrators trained this way work in 2605.27668. GRPO stays in the plan because it is
   what worked in the two closest studies.
5. **Never pick "the sample that scored best"** as a target. For one yes/no event that is always the most extreme answer on the lucky
   side, which is the same failure as the collapse above.

### Can Qwen3 remember our answers?
No. This does not depend on a stated knowledge cutoff, and Qwen publishes none (OpenForecaster says the same; asked directly, the models
give inconsistent dates). It rests on file dates: the Hugging Face history shows the weights of Qwen3-1.7B uploaded on 28 April 2025 and
Qwen3-4B-Instruct-2507 on 5 August 2025. Later commits touched only the readme, licence and tokenizer files. We use the cached
snapshots `70d244cc` and `cdbee75f`. Every training question is dated 1 September 2025 or later. Qwen3.5 is in our cache too, but its
cutoff was not checked, so **it is not used**.

## 2. What data we really have

Counted on 23 December from `kalshi.db`, read-only, without selecting an outcome. Of 162,498 events, almost all are gold, currency
and weather ladders that open and close within a day. The path down to usable events:

| Step | Events |
|---|---:|
| In the database | 162,498 |
| Left after removing the D-54 list (3,770 events), the older line's TUNE events (203), the pilot's candidates (72) and events with nothing settled | 148,626 |
| Not sports | 148,590 |
| Fits a split of section 4, open at least a day and forecastable at least a day before its deadline | about 7,400 |
| After D-49's rule: a recurring series counts once per month | 3,127 |
| After the topic and cluster caps of section 5 | **about 2,180** |

| | Training | Tuning | Test |
|---|---:|---:|---:|
| Events | 1,221 | 317 | 643 |
| Separate clusters (rough rule) | 831 | 216 | 421 |
| With a stored market price | 1,023 | 225 | 435 |
| Politics | 396 | 105 | 202 |
| Elections | 244 | 56 | 127 |
| Economics | 158 | 47 | 87 |
| Science and technology | 67 | 47 | 96 |
| Markets and commodities | 183 | 47 | 96 |
| Companies | 87 | 0 | 3 |
| Weather | 20 | 15 | 32 |
| World and other | 66 | **0** | **0** |

By deadline month: Sep 2025 61, Oct 63, Nov 65, Dec 263, Jan 2026 73, Feb 66, Mar 110, Apr 141, May 169, Jun 210, Jul 114, Aug 203,
Sep 185, Oct 242, Nov 216. These are estimates. Two things will lower them: the twin rule (section 5) and a proper table of election
dates, for which I used a stand-in. Polymarket adds roughly 50 geopolitics events to **training only**.

**The rule-made questions of PR #52 are not used.** Its document says nothing may be trained on them until the twin rule has run against
the held-out events or the architecture chat accepts the limit. Neither has happened.

## 3. Rows and prompt

One row is one question on one date. `as_of` is 00:00 UTC of that date, and everything in the row was public before it.
The exact fields and rules are in `DATASET_SPEC.md`. The user message has these parts, in this order:

1. `DATE`, `QUESTION`, `RULES` (shortened), `DEADLINE` as the wording states it, and the days left.
2. `IN PLAIN WORDS`: the block written by code. The YES condition as a sentence; the latest earlier result and how far it is from the
   threshold; how many of the last (up to six) results would have resolved YES; for "which one" questions, the number of outcomes listed.
3. `STARTING RATE`: how often similar questions resolved YES, counted only from questions settled before `as_of`, with the count.
4. `RELATED MARKETS`: up to five prices of *other* events, and their average in words.
5. `HEADLINES`: up to five dated headlines, or "none found". For 2025 dates it says that no archive exists.

Hidden from the model: this question's own price, every other rung or outcome of the same event, and any market linked to it as a twin.
A person asking about something with no market would not have those either.

Two system messages, both fixed now:
- **Direct:** `You estimate how likely it is that a question resolves YES. Use only the message below. Everything in it was known on the
  date shown. Do not use knowledge of later events. Will it resolve YES? Answer with one word: Yes or No.`
  The probability is read from the model's scores for the two words, or from the probability head. No text is generated.
- **Reasoned:** the same first four sentences, then `Reason in at most four short sentences. Then write a last line exactly like this:
  Probability: 0.37`. Four samples (temperature 0.7, top-p 0.95, at most 200 tokens); the forecast is the mean of the readable ones. If
  none is readable, it is the category's starting rate.

All probabilities are clipped to [0.01, 0.99] before scoring, for every method.

**News.** D-84 said "not now" to news. Arjun's worklist of 23 December asks for dated headlines in this dataset, and I read that as
reopening it for this line only. Two configurations run without headlines, so we will see what they add.

## 4. Split

| | First `as_of` | Last deadline | Settled no later than |
|---|---|---|---|
| Training | 2025-09-01 | 2026-06-30 | 2026-07-07 |
| Tuning | 2026-07-08 | 2026-08-31 | 2026-09-07 |
| Test | 2026-09-08 | 2026-11-30 | before 2026-12-01 00:00 UTC |

So every answer the model learns from was public before the first tuning question was asked, and the same again for the test. No event and
no cluster is in two splits. A cluster that would be is kept in the later split and dropped from the earlier one.

**Why the split uses the stated deadline.** A "will X happen by December" question settles early exactly when X happens. Choosing
questions because they have already settled would fill the data with YES. So a question enters by its stated deadline, and its forecast dates are
drawn from its planned life before we look at when it closed.

**Horizons:** 1 to 7, 8 to 30 and 31 to 60 days before the deadline, at most one date in each.

## 5. Caps and clusters

- Recurring series: one event per series per deadline month (D-49).
- Training: at most 2 markets x 3 dates = 6 rows per event. Tuning and test: 1 market, up to 3 dates.
- Largest share of a split's events: elections 20%, markets and commodities 15%, science and technology 15%, companies 10%, weather 5%.
  Politics, economics and world affairs have no cap.
- No cluster may hold more than 2% of a split's events (D-49).
- **Cluster:** everything that one real-world fact decides. Same event; or linked by the twin index; or, for economics, markets and
  weather, same topic and same deadline day; or, for elections, same election day in the same country.
- **One official row per event** in tuning and test (`primary = 1`), picked by hash. All official numbers use only these rows, so each
  event has one vote. The other rows are for descriptive charts of the horizon.

## 6. Scores

- **Primary: Brier score** against the real outcome. Lower is better.
- Secondary: log score, AUC (does it rank YES above NO?), calibration error in 10 bins, and the average forecast against the YES rate.
- **Yardstick:** on rows that have a stored market price, the market's own Brier score and our average distance from its price. Never a
  success criterion.

## 7. The success rule

*Candidate* = the configuration with the lowest tuning Brier score among those that were trained with 3 seeds and the average of rung 7, if
that contains a trained model. It is fixed in writing before the look. If no configuration got 3 seeds, the best one with a single seed is used, P1 is
judged on it alone, and the write-up says so.

- **P1, training helps.** Candidate against its untrained reference, which gets the same information. If the candidate has no anchor, the
  reference is the untrained model of the same size, prompt and readout, with a Platt calibration fitted on training rows. If the candidate
  is anchored on the baseline (section 9) or averages in the baseline, the reference is a logistic regression, fitted on training rows, on the untrained model's
  forecast *and* that baseline.
- **P2, our model adds something.** Candidate against the best no-language-model baseline, chosen on the tuning data and frozen.

**Interval, exactly.** For each official test row, d = (candidate error) - (reference error), where the candidate's error is the mean of
the Brier errors of its three seeds. Resample whole clusters with replacement 10,000 times
(`numpy.random.default_rng(20261223)`), each time computing (sum of d) / (number of rows). The interval runs from the 2.5th to the 97.5th percentile.

- P1 **holds** if the whole interval is below 0 and each of the three seeds has a negative average difference.
- P2 is tested **only if P1 holds**, so the pair has a 5% false-alarm rate without further correction. It holds if its whole interval is
  below 0. If P1 fails, P2 is still printed and labelled descriptive.
- The interval covers which questions we happened to get. It does not cover the luck of training, so the three seeds are printed too.

If the candidate is an average of models (rung 7), it is one forecast, and "each of the three seeds" does not apply.

Planned checks, descriptive only: clusters by calendar week; each topic with equal weight; without elections; only rows whose market price was
between 0.05 and 0.95; all rows; by horizon; with and without headlines. By topic: intervals are shown and no claims are made.

## 8. How small a difference could we see?

Two forecasts that typically differ by 0.15 have a per-question standard deviation of about 0.12 for the Brier difference (0.08 if they
differ by 0.10). I got both from a small simulation. The number of independent questions is uncertain, because related questions
move together: 643 if they were all independent, about 470 with modest dependence (correlation 0.15), and 185 in the worst case.

| Improvement detected 4 times out of 5 | Test, modest dependence | Test, from best to worst case | Tuning, modest dependence |
|---|---:|---:|---:|
| P1: trained against untrained (0.118) | **0.015** | 0.013 to 0.024 | 0.021 |
| P2: trained against the formula (0.08) | **0.010** | 0.009 to 0.017 | 0.014 |

Published gains against an untrained model of our size are 0.016 to 0.025, so P1 is worth testing but is not a sure thing. Published
gains over a simple formula are about zero, so P2 will probably come out as "not shown". The tuning set is small, and differences below about 0.01
between two configurations there are mostly noise. That is why the list below is short.

## 9. The ladder

Tuning looks are written to `model_data\looks.jsonl` (time, configuration, file hash, score). **At most 30** in total. "Beats" on tuning
means a lower average, and for three seeds that at least two of them are lower. It is a budget rule, not evidence.

| Rung | What runs | Go on if |
|---|---|---|
| **0 Data** | The leak tests and counts of `DATASET_SPEC.md` | All leak tests pass, and there are at least 500 training, 150 tuning and 250 test events. Otherwise stop and write an amendment |
| **1 No language model** | B0 category rate. B1 counting rule. B2 logistic regression. B3 boosted trees. B4 logistic regression on question words plus B2's features | Always. The best on tuning becomes *the baseline* |
| **2 Untrained** | U1 4B direct, no block or rate. U2 4B direct, full. U3 4B reasoned, full. U4 1.7B direct, full. U5 qwen3:8b through ollama, reasoned, thinking off, full. U6 = U2 without headlines | Always. If U1 beats U2, tell the lead: the block has a fault |
| **3 Calibrated** | Platt (two numbers, fitted on training rows) on U2 to U5, and the stack of U2, U3 and U4 with the baseline. For the reasoned models the fit uses 300 training events, the latest by deadline, one row each, because sampling is slow | Always |
| **4 Outcome training** | Table below, seed 0. Then seeds 1 and 2 for the best | The best of rung 4 beats everything in rungs 1 to 3 |
| **5 GRPO** | G1: 1.7B, seed 0. Then G2: 4B, seed 0, then 1 and 2 | G1 runs if U3 has AUC of at least 0.60 on tuning, **whether or not rung 4 passed**. G2 runs if G1 improves on its own untrained 1.7B by at least 0.005 |
| **6 Own samples** | 4B, 8 samples per training question, supervised training on them with weights exp(reward / 0.25). Never only the best one | Only if G1 passed and at least 8 GPU hours are left |
| **7 Average** | Mean of the log-odds of the three best *different* configurations. The baseline may be one of them | Always; it costs nothing |

Rung 4, all with the direct message and the probability head (seed 0):

| | Model | Starts from | Target | Learning rate |
|---|---|---|---|---|
| T1 | 1.7B | nothing (0.5) | outcome | 1e-4 |
| T2 | 1.7B | the baseline | outcome | 1e-4 |
| T3 | 4B | nothing (0.5) | outcome | 1e-4 |
| T4 | 4B | the baseline | outcome | 1e-4 |
| T5 | 4B | better of T3 and T4 | outcome | 3e-5 |
| T6 | 4B | best so far | half outcome, half price seven days later (where stored) | best so far |
| T7 | 4B | best so far, no headlines | outcome | best so far |
| TX | 1.7B | better of T1 and T2 | **outcomes shuffled between events** | 1e-4 |

"Starts from the baseline" means the model's first answer *is* the formula's answer, and it learns only a correction from the text. The
formula's numbers for training rows must come from 5-fold fits that leave the row's cluster out. Otherwise the model learns to trust a
formula that has already seen the answer. TX is a control: if it improves on tuning too, something is leaking, and everything stops.

Common settings: LoRA rank 16, alpha 32, dropout 0.05; head learning rate 1e-3; 2 epochs; 16 rows per step; at most 1,600 prompt tokens;
the 4B in 4-bit (NF4). Loss: log loss against the outcome, each row weighted by 1 / (rows of its event). Take the final weights. There is
no early stopping, because choosing a checkpoint would cost extra tuning looks.

A trained candidate may get one Platt calibration fitted on tuning rows. When it is compared on tuning, that calibration is cross-fitted over 5 cluster folds.

### GRPO settings
Reasoned message. TRL 1.19, `scale_rewards="none"`, `beta=0` (no KL penalty). 4 samples per question and 4 questions per step.
Learning rate 1e-5, cosine decay, 10% warm-up, one pass. Temperature 1.0, top-p 1.0, at most 200 new tokens. LoRA rank 16, alpha 32,
**dropout 0**. Reward: 1 - (p - y)² + 0.5 for a readable answer, -1 for an unreadable one. One row per training event, picked by hash.
TRL's default for `scale_rewards` is `"group"`, the setting that collapsed in the published study, so a test must check that the value is `"none"`.

**Speed first:** time 20 questions. If one pass would take more than 6 hours, use the first questions in hash order that fit in 6. If
fewer than 400 fit, do not run.

### When a run stops itself
- Loss is not a number, or memory spills to a point where a step takes 3 times its median: stop, and let the queue go on.
- GRPO, checked every 20 steps on the last 160 answers: more than half are below 0.02 or above 0.98 (collapse), or the spread of answers
  across questions is below 0.03 (it says the same thing every time), or under 80% are readable. Stop and record it as failed.
- A run that stopped itself is not repeated with other settings unless there is an amendment.

## 10. Looks

| Split | Looks |
|---|---|
| Training | Free (cross-validation by cluster) |
| Tuning | At most 30, each logged |
| **Test** | **One.** All methods are scored in the same run |

Before the look, commit `docs/model/TEST_FREEZE.md` with: the candidate and its three weight hashes, both references, the baseline, the
dataset hashes and the scoring script's commit. The script writes a marker file before it reads an outcome, and refuses to run if the marker exists.
If it crashes after that, fix only the crash and report it.

**The look happens even if nothing passed its rung,** with the best trained configuration we have. A clear negative on unseen
questions is a result. If the look can't be made by the last session (Fri 26 Dec), the test stays locked and the write-up says so.

## 11. Time on the GPU

Measured on this card: 4B in 4-bit, 0.70 s per row and pass (7,242 row passes in 5,103 s; prompts mostly 330 to 480 tokens). 1.7B: about
0.45 s. GRPO in November, 32 answers a step: 1.7B 92 s, 4B 171 s, with some memory spill. **Everything below is an estimate** for about 4,200
training rows and prompts about twice as long.

| Run | Hours each | Total |
|---|---:|---:|
| Untrained and calibrated (rungs 2 and 3; the two reasoned models take most of it) | | 8 |
| 1.7B outcome training: T1, T2, TX | 1.5 | 4.5 |
| 4B outcome training: T3 to T7, then 2 more seeds | 3 | 21 |
| GRPO 1.7B, one pass over about 1,200 questions | 4 | 4 |
| GRPO 4B, three seeds, capped at 6 hours | 6 | 18 |
| Test look: 1 hour if the candidate answers directly, up to 7 if it reasons (two methods, about 2,600 samples each) | | 1 to 7 |

That is more than we have: roughly 24 hours before Thursday's 10:30 stop, and what is left from Friday. **Order of priority:** rungs 1 to 3; T1, T2,
T3, T4; TX; two more seeds of the best; G1; T7; T5; T6; G2; rung 6. Time the first 20 steps of each run and replace these
estimates.

## 12. What we will say

| Result | The sentence |
|---|---|
| P1 and P2 hold | "On N unseen questions, training on outcomes improved our small model, and it added information beyond a simple statistical model. The market was still ahead by X." |
| P1 holds, P2 does not | "Training on outcomes made the model better than it was, but not measurably better than a simple formula. A gain of more than X is unlikely." |
| P1 does not hold | "With about 1,300 training events, we could not show that training on outcomes helped. We could only have detected an improvement of about 0.015." |
| The candidate is clearly worse | "Training made it worse. The likely reason is ..., and here is the evidence." |

X is the end of the interval. In every case we also say that these are US-heavy Kalshi questions with no world affairs in the
test, that the model never saw the market's price, and that one test period is one test period. **We never say that it beats the market**,
even if a number points that way. If P1 or P2 fails, `/forecast` may still offer the model as an experiment, labelled with this result.

## 13. What the next builder has to change in the code

- `src/implied/distill/data.py` fixes the older line's dates, system message and price target. Do not edit those: add a new module
  (`outcome_data.py`) with its own guard. Keep the D-54, D-49 and duplicate checks.
- `trainer.py` needs: the new message, `target_source = "outcome"`, a weight per row, no anchor (`anchor_b=False` exists) and the shuffled control.
- `src/implied/forecaster/train.py` has the GRPO plumbing. Its reward is for a different task, so write a new reward function.
- Set `HF_HUB_OFFLINE=1`. All runs go through the GPU queue. Unload ollama's models with the normal API call before a run.

## 14. Amendments

**Amendment 1 (23 Dec 2026, 05:40, by the lead of Prompt 90; before any data was built and before any training).**
Section 9 lets a trained candidate have one Platt calibration fitted on tuning rows. The references of P1 and P2 were calibrated on training
rows only. That would give the candidate newer information than its opponents have, and a gain could then come from the calibration and not from the training. So:
if the candidate uses a calibration fitted on tuning rows, then the P1 reference and the P2 baseline each get one fitted in exactly the same way on the
same rows, and it is frozen in `TEST_FREEZE.md`. If the candidate uses none, they get none beyond what section 7 describes. The same holds when they are
compared on tuning (cross-fitted over the same 5 cluster folds).

**Amendment 2 (23 Dec 2026, 06:10, by the dataset builder B3; before the first build and before any training).**
I ran the counting steps on the real databases while writing the code. I saw how many events each rule keeps. I did not look at an outcome, a
YES rate, a price or a forecast. Six points of the plan and of `DATASET_SPEC.md` had to be changed or made exact:

1. **Clusters of periodic questions.** The twin rule reads wording without dates and allows 45 days between deadlines. It was written for one day's list
   of open markets. Over 15 months it links April's CPI to May's, May's to June's, and so on, until one chain covers all three splits. "Kept in the later split
   only" then deletes most of training and tuning: 523, 80 and 327 events were left, and 80 tuning events is below the limit of 150. Next month's CPI is a
   different fact. So a wording link or a shared-name link between two events with *different deadline days* does not count when both are periodic: a recurring series, a series
   with at least three deadline days, or economics, markets and weather. It still counts for "before <date>" questions outside those three topics.
   The other links (same event, same deadline day, same election day) are unchanged. **The weakness:** neighbouring months of one series do
   move together a little, and the bootstrap will not see that. The planned check "clusters by calendar week" and a new one, "clusters by series", are shown next to the main result.
2. **The rule for excluded events is not touched by point 1.** Everything linked to a D-54, older TUNE or pilot event is dropped, periodic or not, by wording, situation, named person or US presidential race.
   Added at 06:26, after check R2 **failed** on a trial build (5 question markets and 2 related markets were twins of excluded events): the similarity limit for this exclusion
   is now 0.05 below the twin module's (0.55 instead of 0.60), because the similarity depends on which markets are compared. That can only drop more. Two faults were repaired as well:
   a deadline that is only in the rules was read once per event instead of once per market, and the twin rule read the rules of a similar market instead of the market's own.
   The same trial build failed check R6 (AUC 0.612 against a limit of 0.60). That limit has not been changed, and nothing was changed to get under it.
3. **Topic "companies".** Kalshi filed company numbers (bookings, deliveries, IPOs) under "Companies" until about June 2026, and later under "Financials". The same series would be
   "companies" in training and "markets" in the test. Its tags did not change, so they decide.
4. **Deadlines.** (a) "GDP growth in Q3 2026" with event ticker `-26OCT30`: the deadline is 30 October, when the number comes out, and not 30 September. Economics and companies only. (b) Polymarket:
   the date in the title if it has one, because the scheduled end is sometimes another day. (c) `election_dates.csv` has two more columns. `known_from` is the day a snap election or by-election was called,
   and no row is dated before it. `match` says which event titles the date is for.
   (d) An event with several deadlines ("before June", "before July") uses one of them, picked by hash inside its latest split.
   (e) Added at 06:23, after reading rows of a trial build and before the final one: if the wording names only a month but the first sentence of the rules gives a day
   ("before May 17, 2026"), that day is the deadline and not the end of the month. This was a fault in the deadline shown, found in about five training events; I had seen training and tuning
   outcomes by then, but none was used to choose the change.
5. **Starting rate, made exact.** An event counts once all its markets are settled and its last deadline is over. In numeric ladders the middle half of the rungs is counted, because our questions come from there. The
   topic line follows our own row rules: one event per recurring series and month, four for other series, each on its own planned date in the same horizon bucket.
   An earlier result is shown only if the number explains how that event's own markets were settled. This catches values stored in other units.
6. **Headlines.** The search and its rarity weights run inside the 30 days before `as_of`, so older articles can't push out recent ones.

**Amendment 3 (23 Dec 2026, 06:38, by B3; before any training). Real counts and what we can detect.** Training 875 events (588 clusters, 2,716 rows),
tuning 213 (154, 350), test 460 (309, 823), instead of about 1,300, 185 and 643. With the formula of section 8 (2.8 x standard deviation / square root of the
independent questions; the count is 372 of the 460 at correlation 0.15, 460 at best and 178 at worst), the test can detect an improvement of **0.017 for P1** (0.015 to 0.025)
and **0.012 for P2** (0.010 to 0.017), 4 times out of 5. On tuning it is 0.024 and 0.016. Published gains for P1 are 0.016 to 0.025, so a real gain could well be missed.

**Amendment 4 (23 Dec 2026, 10:25, by the training builder B4, on the lead's decision of 06:14; before any score on tuning rows, and before
any real row was given to a model).** The build used is `07ecc5af` (B3's build without headlines, commit `7cd0639`, checks R1 to R7 read and passed).

**1. Rungs 1 to 6 run on the build without headlines. Headlines become a later comparison.**
*Reason:* the headline archive starts on 6 January 2026. Training rows before that date can only say "no archive exists", while every tuning and test row has one. So
the headline part would differ between training and tuning, and the model could learn from that difference. Running rungs 1 to 4 on both builds
would also break the limit of 30 looks, and the GPU would stand idle until the headlines are ready.
*Risk:* if headlines help a lot, only one training run (three at most) will have used them, and we may miss most of that gain.

**2. The new list.** All rows below use the message without headlines, unless they say otherwise.

| Run | What it is now | Looks |
|---|---|---:|
| B0 to B4 | as before (the feature "number of headlines" is always 0). The best on tuning is *the baseline*, also for the headline arm | 5 |
| U1 | 4B direct, no block and no rate | 1 |
| **U2** | 4B direct, block and rate. **This is what was U6, and it is now the standard untrained 4B.** "U1 against U2" compares these two | 1 |
| U3, U4, U5 | as before | 3 |
| C2 to C5, S | U2 to U5 with a two-number calibration; S is the stack of U2, U3, U4 and the baseline | 5 |
| T1, T2, T3, T4, TX | as before | 5 |
| Seeds 1 and 2 of the best of rung 4 | same rule as before | 2 |
| G1 | as before | 1 |
| **HU** | the headline arm's untrained model **with headlines**: the 4B (U2) if the best of T1 to T4 is a 4B run, the 1.7B (U4) if it is a 1.7B run | 1 |
| **HT** | the best of T1 to T4 trained once more **with headlines**, seed 0 | 1 |
| HT, seeds 1 and 2 | only if HT beats everything in rungs 1 to 4 and HU | 2 |
| A (rung 7) | as before; HT may be one of the three, HU may not | 1 |
| T5, T6 | as before | 2 |
| **Sum** | | **30** |
| U7, G2 (three seeds) | U7 is the untrained 1.7B with the reasoned message: the plan's gate for G2 needs it and did not list it | 4 |

- **T7 is dropped**, because it is now the same as the standard run. The old U6 is now U2.
- The sum is exactly the limit. So U7 and G2 run only if gates before them say no and set at least that many looks free. The code keeps the looks of every more important
  run free (order of the table) and refuses the others. Expected: 26 to 30. If both seed gates say no it is 26, and up to 4 are left for U7 and G2.
- **The headline version can become the candidate only like any other: with 3 seeds.** Its untrained reference for P1 then also sees headlines (HU, with a
  calibration from training rows with headlines, or the regression with the baseline if it starts from the baseline), so both sides have the same information.
- "With and without headlines" in section 7 is HT against the run it repeats.

**3. How small a difference can we see, with the real counts?** Same method and the same assumed spreads as in section 8 (0.118 for P1, 0.08 for P2).
Real events: 875 training, 213 tuning, 460 test. Clusters: 588, 154, 309. The number of independent questions in the test
is 460 at best, about 372 with modest dependence (correlation 0.15 inside a cluster) and 178 in the worst case.

| Improvement detected 4 times out of 5 | Test, modest dependence | Test, from best to worst case | Tuning, modest dependence |
|---|---:|---:|---:|
| P1: trained against untrained | **0.017** | 0.015 to 0.025 | 0.024 |
| P2: trained against the formula | **0.012** | 0.010 to 0.017 | 0.016 |

Computed again with separate code, these are the numbers of amendment 3. They replace those of section 8 and of the third sentence of section 12. The published gains for P1 (0.016 to 0.025) are now close to what we can only just see, so "not shown" has become more likely.
**Clusters by series** (B3's check in amendment 2) is computed by the final scorer for P1 and P2. If that interval changes a verdict, the write-up says so beside the main result, not in an appendix.

**4. The last line of the reasoned message.** The frozen wording ends with an example, "Probability: 0.37", and the models copied it. Three wordings were tried on 24 made-up prompts
(96 answers each). Only the format was looked at: no real question and no outcome. Approved by the lead.

| Last sentence | 4B: answers equal to 0.37 | 1.7B: equal to 0.37 | 4B: readable | 1.7B: readable |
|---|---:|---:|---:|---:|
| `... exactly like this: Probability: 0.37` (frozen) | 100% | 72% | 100% | 100% |
| "a last line with the word Probability, a colon and your own estimate ..." | 0% | 0% | 100% | 40% |
| **new:** `Then write a last line in the form "Probability: X", where X is your own estimate, a number between 0.01 and 0.99.` | 0% | 0% | 100% | 94% |

qwen3:8b copied the number in all 32 answers of a smaller test with the frozen wording. U3, U5 and GRPO would have meant nothing. The direct message is unchanged. **New check:** every reasoned run reports how often
its most common number appears, and warns above 30%.

**5. Points the plan left open, fixed now.**
- *B0* is the starting rate of the row's topic as known on its date. *B2 and B4:* the penalty values are scikit-learn's `C`. Out-of-fold forecasts also choose their settings without the row's cluster.
- *The calibration of the direct models* uses all training rows with their weights. The stack uses the 300 rows of the reasoned models, with a light penalty (`C` = 1). A gate compares
  Brier scores as made, with no calibration on tuning rows on either side. The cross-fitted score is written in every line of the ledger.
- *The control TX.* Outcomes are shuffled between whole events only: every event takes the answers of one other event. TX is compared with its own starting point. If it starts from the baseline, that is the baseline.
  If it starts from nothing (0.5), it is a constant: the YES rate of the training rows with TX's weights. Shuffled answers still teach that rate honestly, so comparing with 0.5 would raise a false alarm.
  "Improves" means at least 0.005 lower, or the whole 95% interval below 0. Then everything stops. A smaller dip is reported to the lead, because a run that learned nothing can end slightly lower by chance.
- *Outcome training:* 10 warm-up steps, then a cosine to a tenth of the learning rate, like the older trainer. *GRPO:* `loss_type="dr_grpo"`, the variant of the two closest studies (TRL's own default is "dapo").
- *Slow steps:* a run stops itself after five steps in a row above 3 times the median time per token.

**6. Check R4, read by hand on this build before the first run.** Read: 10 random training and 10 random tuning rows without their answers, and every automatic hit of the check in those two splits.
No text gives an answer away. One fault was found and is left as it is: in four training events (8 rows, all about votes of 4 November 2025) Kalshi filled a poll average into the rules on
election day, up to 17 days after the row's date; in a fifth (approval rating, October 2025) the threshold may also have been filled in later. That number is part of the question and does not
say how it ended. The same search finds no such row in tuning or in the test questions.

**Amendment 5 (23 Dec 2026, 10:40, on the lead's decision of 10:37, written by B4; before any calibration of a language model and before any training on real rows).**
**A calibration takes the model's answer as the model gave it, not clipped to [0.01, 0.99].** Section 3 clips "before scoring". The code also clipped before calibrating, which the plan does not say.
*Reason:* the untrained 1.7B (U4) answers Yes with about 0.9998 to every question. Clipped, that is one constant, so its calibrated version could only be a constant too, although the unclipped answers may still
put the questions in some order. This calibrated model is the opponent in P1 for a 1.7B run, and an opponent made weak by mistake would make training look better than it is.
*What had been seen:* the tuning scores of B0 to B4, U1, U2 and U4 (Brier 0.186 for B1, the best; 0.311, 0.274 and 0.709 for U1, U2 and U4), and how U2's unclipped probabilities are spread. Nobody had looked at how well
an unclipped answer predicts an outcome. U3 was running.

- The two-number calibrations (C2 to C5), the stack S, the calibrated reference of P1 and the regression with the baseline (section 7) are fitted on, and applied to, the log-odds of the stored probability,
  limited to plus or minus 15 so that a stored 0 or 1 stays finite. The output is clipped to [0.01, 0.99] and scored as before. A calibration of a trained candidate (amendment 1) works the same way, on both sides.
- For the reasoned models the forecast stays what section 3 says, the mean of the readable answers. Their answers lie between 0.01 and 0.99 anyway, so nothing changes for U3 and U5.
- Unchanged: the scores of the uncalibrated models, the number of looks, and rung 7, which averages the log-odds of the forecasts as they were scored.
- The "cross-fitted" score in the ledger came from clipped input too. The lines of U1 to U5 keep it (the field `crossfit_input` is missing there). No gate reads that number.

**Amendment 6 (23 Dec 2026, 21:22, by the lead of Prompt 93; before any forecast for a test question was made, and before any run of the study below).**
Seen when this was written: the tuning results of `RUNG_RESULTS.md` (28 looks). Not seen: a test answer, a test price, any forecast for a test question.

**1. Forecasts for the test questions are made before the look, through the GPU queue.** The code (`outcome_model/testset.py`) reads the test *questions* only and has no way to the locked answers. The files are hashed into
`TEST_FREEZE.json`; the look then only adds them up. This changes nothing in section 7: the candidate, P1, P2 and the interval stay as they are.
If seeds 1 and 2 of G2 finish and are scored, G2 is the candidate by section 7. Its reference in P1 is C3 (U3, the untrained 4B with the same message, with its two-number calibration from training rows). U3 without
the calibration is shown beside it, because the calibration carries the bias described in `RUNG_RESULTS.md`. P2's reference is B1.

**2. Everything else is scored in the same single look, as description only:** B0 to B4, the constant training YES rate, U2 to U5, U7, C2 to C5, S, A, T1 to T6, G1 and HT, each with its difference to B1. These are about twenty more numbers, so one of
them will look good by luck. **No claim may rest on them**, and none can replace the candidate.

**3. A study inside the training months: why did training not help?** Exploratory. It uses training rows only, which are free (section 10). It takes no look at tuning, opens nothing of the test, and **cannot change the candidate**. Its rules are
fixed here, before the first run:
- *Two validation blocks, forward in time.* Block 1: training events whose forecast dates and deadlines all lie in February to April 2026 (192 events). Block 2: the same for May and June (192). A model for a block learns only from events
  that were settled before the block's first day and share no cluster with it (367 and 583 events). One official row per event is scored, both blocks together: 384 events, against 213 in tuning. The counts were looked at first; no score was.
- *Runs, three seeds each, settings of the ladder unless named:* **M17** 1.7B from the counting rule B1 (like T2). **M4** 4B from B1 (like T4). **N17** 1.7B from nothing (like T1). **M17e1** one pass instead of two. **M17lr** learning rate 3e-5.
  On block 2 only, M17 and N17 also with one eighth, one quarter and one half of the events (nested, drawn by hash, a new draw for each seed).
- *Question 1, does reading the text add to the rule?* Brier difference M17 - B1 and M4 - B1, with the interval of section 7.
- *Question 2, is it overconfidence?* A logistic regression of the outcome on two things: the rule's log-odds, and the correction that the model made to it. The factor on the correction says how much of it was deserved: 1 = all, 0 = nothing,
  between = right direction but too strong. Interval: 2,000 draws of whole clusters. Also shown: the Brier score if every correction is halved. The gentler runs M17e1 and M17lr answer the same question in another way.
- *Question 3, would more data help?* The Brier score of M17 and N17 at 73, 146, 292 and 583 events. "Still falling" needs the step from half to all to be below 0 with its whole interval.
- *What we will say:* these are answers about the training months, found after the ladder was known, with several comparisons. They suggest what to try next. They prove nothing about the test.
- *Weakness:* the counting rule was picked on tuning, and block 1 has few events to learn from.

**Amendment 7 (23 Dec 2026, 21:30, by the lead of Prompt 93, after a fresh review; before the first forecast for a test question and before the first run of the study).**
A reviewer who wrote none of it checked the code of amendment 6. The runs are unchanged. Three things in how they are *read* are corrected:

1. **Question 2 of the study (overconfidence).** The regression let the rule's own log-odds have a free slope. If the rule is too extreme and the model repairs exactly that, such a regression gives the correction a factor of 0, although it was
   fully deserved (shown by the reviewer on made-up data). Now the rule's log-odds count in full and only the correction gets a factor. The old number is kept as a second one, "beyond a rescaled rule": it says whether the model adds anything about
   the single question, or only repairs the size of the rule's numbers.
2. **Question 3 (more data).** Fewer events also meant fewer training steps, 27 against 216. So one comparison at equal steps is added: all events once (M17e1) against half of them twice (M17x2), on block 2. A gain
   in the first curve that is missing here comes from longer training and not from more events.
3. **P1 of the test.** The reference C3 is the one that section 7 fixes, and it stays. But its calibration came out too high on tuning, which makes it easier to beat. If P1 holds and the candidate is **not** clearly better than U3, the untrained model without
   that calibration (interval below 0), we report "P1 passed by the rule, perhaps because of the bias of its reference" and do **not** say that training helped.

## Sources
- Srikanth, "When Does Brier-Reward RL Help a Small Language Model Forecast?": https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7693362 (abstract page);
  full text and results: https://github.com/anisrikanth/calibrated-forecasting-rl
- "How Proper Scoring Rules Shape LLM Forecasting": https://arxiv.org/abs/2608.28482
- "Scaling Open-Ended Reasoning to Predict the Future" (OpenForecaster): https://arxiv.org/abs/2512.25070
- "Future-as-Label": https://arxiv.org/abs/2601.06336
- "Aligning LLMs with Human Uncertainty: A Beta-Bernoulli Calibrator": https://arxiv.org/abs/2605.27668
- "Can language models forecast inductively?": https://arxiv.org/abs/2612.33534
- Earlier work on the same idea, 14B model, division switched off for the same reason: https://arxiv.org/abs/2505.17989
- Weight dates: https://huggingface.co/Qwen/Qwen3-1.7B/commits/main and https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commits/main
