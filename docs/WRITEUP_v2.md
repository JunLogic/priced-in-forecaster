# Priced In: what we tried, what failed, and what is left standing

**Draft, 25 December 2026.** The locked test of our own model was opened on 24 December, once: we could not show that training helped. One thing is still open and is marked **[OPEN]**: the track record, where one
of 30 questions has been settled. The main numbers have their source at the end. Differences come with 95% intervals that resample whole events or groups of related
events, because ten questions about one election are one lesson, not ten.

## The short version

We set out to forecast questions that have no market, using the markets, news and past cases around them. After four weeks:

1. **No small model that we trained clearly beat a simple rule.** This held for four different training targets. The last one had a locked final test on 460 later questions, with the rule fixed before any training. We could not show there either that training helped.
2. **Related market prices carry real information**, and an AI model can use it. That is the one positive signal that keeps coming back.
3. **We cannot show that our forecasts are as good as the market's.** On questions with a price, the price was far closer to the truth than the untrained models and formulas that we checked on the same questions.
4. **What is new is the form:** a forecast whose every step can be opened, disputed and recalculated. That is a design claim. We have not yet tested whether it helps people.

## 1. The idea

Robert Aumann showed in 1976 that two people with the same starting beliefs cannot agree to disagree, once their numbers are common knowledge. Real people are not in
that position. But it suggests a useful rule for a forecasting tool: show the starting point, each piece of evidence and how much it counted, so that somebody who ends
at another number can see which step they disagree with. Aumann's theorem inspired the design. It does not make any forecast right.

A forecast is built like this. Code finds similar past cases and counts how they ended. Code finds related markets, and hides any market that asks the same question. A language model
judges which evidence counts and how strongly, in words. Code does the sums, checks them, and refuses a result that breaks a rule. The model never writes the final number.

## 2. What we tried to train

| Attempt | Target | Data | Result on later questions | Verdict |
|---|---|---|---|---|
| 1. Copy a formula (1.7B) | mostly the choices of our own rules | 2,486 examples: 1,928 from the rules, 497 that copy the nearest price, 61 from a small open model | **worse** than the rules: -0.064 KL [-0.114, -0.020] | failed its registered gate |
| 2. Practise for a reward (1.7B) | distance to a hidden price | 402 prompts | not better than attempt 1, and probably worse: -0.078 KL [-0.163, +0.001]; against the rules -0.142 [-0.222, -0.071] | failed its registered gate |
| 3. Learn from prices (five models, 1.7B and 4B) | the price a week later | 3,621 or more rows | best +0.0108 KL [-0.0034, +0.0245]; no interval is clear of zero | line closed |
| 4. Learn from what happened (1.7B and 4B) | yes or no | 875 events | final test: +0.010 Brier [-0.002, +0.023] against the same model untrained (here lower is better); see below | failed its fixed test |

In attempts 1 to 3 a positive number is good. The unit is KL divergence, the extra cost of believing our number when the price is right. In attempt 4 a negative number is good.

**The final test of attempt 4.** 460 questions, one per event, with deadlines from 9 September to 30 November 2026. They stayed locked until everything was fixed: the model, the opponents, the forecasts and the scoring. Then we looked once. The unit is
the Brier score, the squared miss; lower is better.

| Forecaster | Brier | What it is |
|---|---:|---|
| Small formula, no AI | 0.195 | logistic regression on past rates, days left and related prices, fitted on the training questions |
| 8B, untrained, reasons first | 0.211 | a bigger model that we did not train |
| Always 28%, the share of yes in training | 0.218 | |
| 4B, untrained, with a two-number correction | 0.219 | the opponent fixed in advance |
| 4B, after reinforcement learning | 0.229 | our candidate, the mean of three runs: 0.224, 0.229, 0.233 |
| 4B, untrained | 0.231 | |
| Counting rule: how often such questions ended in yes | 0.236 | the best single method on the earlier questions |

- **The fixed question: did training help? We could not show it.** Our trained model minus its corrected untrained self is +0.010 [-0.002, +0.023], and all three runs lie on the wrong side. Without the correction the two are level (-0.002 [-0.007, +0.004]).
  With 875 training events that is what we can say. The test could only have shown an improvement of about 0.017 or more, so a smaller gain is not ruled out.
- **What to keep in mind.** The model never saw a market's price. The questions come from one exchange and are mostly about the United States, and one test period is one test period.
- **The market is far ahead:** 0.109 on the 274 questions that have a price, where our trained model scores 0.224. On the 194 questions with a price between 5% and 95%, the ones still open, our trained model was worse than its untrained opponent: +0.036 [+0.015, +0.058].
- **Our favourite simple rule did not hold up.** On the earlier questions the counting rule was the best single method. Here it was behind "always 28%", though not clearly (0.018 worse, interval -0.001 to 0.037). We had chosen it as the best of several, and such a choice is often partly luck.
- **The formulas that were fitted on the training questions did best among our own methods.** That was not a question we had fixed in advance, and it is one of about twenty numbers from the same look, so it is an idea for the next test and not a result. We checked it afterwards in the training months: the formulas
  were also ahead of the counting rule, though not clearly (-0.014 [-0.036, +0.007]).

**What we saw before the test.** 213 earlier questions, from July and August, were used to choose between versions:

| On the earlier questions | Brier | Against the counting rule |
|---|---:|---:|
| Counting rule | 0.186 | |
| Always 28% | 0.200 | +0.014 [-0.013, +0.041] |
| 4B, untrained, reasons first | 0.206 | +0.020 [-0.012, +0.053] |
| 4B, after reinforcement learning (mean of three runs: 0.206, 0.207, 0.202) | 0.205 | +0.019 [-0.012, +0.051] |
| 4B, trained on half outcome and half later price (best without reinforcement learning) | 0.211 | +0.025 [+0.000, +0.050] |
| 1.7B, after reinforcement learning (one run) | 0.231 | +0.045 [+0.016, +0.074] |
| 1.7B, untrained, reasons first | 0.262 | +0.076 [+0.041, +0.112] |

- **Reinforcement learning did improve the small model there** (-0.031 [-0.053, -0.010] against itself untrained, one run). It did nothing for the bigger one (-0.001 [-0.009, +0.007], three runs together). In the final test the small one scored 0.242 and its
  untrained self 0.264. We did not work out how sure that gap is, and both were worse than always saying 28%.
- **Headlines did not help** in the one run that had them (+0.022 [-0.010, +0.053]). Only about a quarter of the rows had any.

**Why so little?** The scarce thing is separate events. A year of public questions gives us about 1,500 usable ones, 875 of them for training, and the answer to most of them is not in the question's text. The two published studies
closest to ours do not contradict this. In one (arXiv 2612.33534) the prompts held the market's price history. In the other (SSRN 7693362) the trained model did not beat a logistic regression.

**A study inside our training months** (33 runs, 384 events, exploratory) points the same way. Starting from the counting rule, reading the question made every version worse: +0.034 [+0.015, +0.052] for the 1.7B and +0.061 [+0.034, +0.085] for the 4B model. It was not
only overconfidence: even half of each correction did not help, so the corrections were mostly noise. And from 292 to 583 events there was no clear gain (-0.004 [-0.035, +0.028]). More of the same training would probably not have saved it.

## 3. What the evidence does support

- **Clues from related markets inform a model.** In a registered study of 287 events, adding a list of related markets cut the loss of the same frozen model by 0.047 KL [+0.024, +0.072]. The same study could
  not say that the model beat a constant, because a check could not rule out that it remembered some outcomes. The code printed that verdict by a rule fixed in advance.
- **The same holds for the tool.** With and without market inputs: 0.111 KL closer to the hidden price [0.033, 0.219]. That is a small test, on 17 questions.
- **Between a local model and a frontier model with the same tools we saw no clear difference:** +0.012 KL [-0.014, +0.039] on 39 questions, measured against a hidden market price and not against outcomes. That does not show that they are equal. The interval allows a small loss, and this holds for the old version of our tool only (see part 5).

## 4. Three experiments you can open

- **The Aumann Room.** Two different models each read half the evidence and then tell each other a number and a reason. Ideal agents would agree. Ours hardly moved: one went 3% of the way to the other's number and the other 2% away from it, neither clearly different from standing still. Their agreed number was no
  better than a plain average (+0.025 KL [-0.035, +0.096], 15 questions).
- **The time machine.** A small model that cannot remember 2026 forecasts seven questions week by week, from the headlines of each date and the prices of other questions. On average the market was 32 points from the ending and our line 64. The headline that the model
  named as its reason explained little of its jumps. We picked questions whose price moved a lot, so this does not measure skill in general.
- **What if?** Switch an event on and the sum runs again. The strengths are assumptions, written by an AI, and labelled as such.

## 5. Where our own checks caught us

- **The clearer version is not shown to forecast better.** We rebuilt the reasoning so that people can follow it, then compared it with the old one three times. On 6 clean questions every average leaned against it (KL +0.072 [-0.046, +0.205]).
  On 32 clean questions, fixed beforehand and scored once on 25 December, there is no clear difference: +0.003 [-0.030, +0.058] (**SMOKE**; distance to a hidden market price, above 0 means the new one was further away).
  A second comparison on 37 clean new questions, scored once on 27 December: again no clear difference, -0.024 [-0.078, +0.027]. Both together, 69 questions: -0.011 [-0.045, +0.025]; the plan allows no third run.
  It could still be somewhat worse. We keep it because it explains itself, and **we do not say that it is as good**.
- **With the small local model, the clearer version was further from the price.** On 36 fresh questions the clearer version was further from the hidden price than the old one: +0.102 KL [+0.005, +0.199], and +0.160 [+0.012, +0.327] after a repair. The repair itself made no clear
  difference (+0.058 [-0.077, +0.206]); that was the main question fixed beforehand. About half of its forecasts failed our checks, against 5 of 36 for the old version.
- **Forecasts had seen betting odds.** Two published forecasts had met them in a web search, and the pages did not say so. A fresh AI reviewer found it. Now every search is scanned, and the page carries a warning. The scan is not perfect: on 25 December another check found a price that it had missed, in one of the 30 frozen forecasts. That wording is now caught.
- **One question, two answers.** The same question gave 9% and then 48%, mainly because the model had chosen a different group of past cases. Now it looks for past cases twice and weighs the news three times, and the page shows the spread. The three answers share one start, so a whole new run can still differ more.

## 6. How we keep ourselves honest

Rules, data and code are committed before a result is opened. The number of looks is limited, and code counts them. We plant a fact from the future and check that our tests catch it. Separate AI sessions that wrote none of the code review it and can stop a release. They did. They are not outside experts.
Answers of Claude or ChatGPT are never used as training targets. (In attempt 1, 61 of the 2,486 examples were written by a small open model, Qwen3 8B.) Thirty questions were frozen on 21 December, before any of them was settled: **[OPEN]**, too few have been settled to say anything.
The first one was a bad miss. Will an AI lab solve a Millennium Prize Problem before 2027? The market said 95%, our two models 5% and 21%, and it happened. The larger model had read about the new proof. It judged that the proof would not be recognised, or
reported as proven, in the ten days left, as the rules require. It also leaned on the low prices of two narrower or stricter markets. One question is not a score, but the mistake is worth knowing.

## 7. What we do not claim

We do not beat prediction markets. We have no long track record. Most of our data is about the United States, and only 31 of the 460 test questions are about world affairs. Several studies above are small and marked as such. Many comparisons
were made, so a single good-looking number among them means little.

## 8. What we would do next

More separate events rather than bigger models. A comparison of the old and new reasoning on at least a hundred fresh questions. And the test that matters most for the idea: do people who can see and argue with every step end up with better numbers of their own?

## Sources

| Claim | File (branch) |
|---|---|
| Attempts 1 and 2; clue study; memory warning | `docs/WRITEUP_DRAFT.md`, sections 3.1 and 3.7 (`writeup`) |
| Attempt 3 | `eval/qwen_select/RESULT.md` (`qwen-select-s2`, cc1971c) |
| Attempt 4 | `docs/model/TEST_RESULT.json` (the one look), `RUNG_RESULTS.md`, `TRAINING_PLAN.md` with amendments 1 to 7 (`outcome-night`); the small model against itself: `model_data/learn/g1_minus_u7.json` |
| With and without markets; local against frontier | `HANDOFF_MASTER.md` section 2 (skill-bench-2, pooled) |
| Aumann Room; time machine; What if? | `docs/method/AUMANN_ROOM.md` (`aumann-room`); `time-machine` e81d1ef; `what-if` f50f83e |
| New against old reasoning | `docs/method/COMPARE_RESULT.md` (32 questions), `docs/method/REPEAT_RESULT.md` (37 questions), `docs/method/A5_RESULT.md` (6 questions) |
| The small local model with the clearer version | `docs/method/LOCAL_AB_RESULT.md` (`a5-why`, copied to `front-door`) |
| The first settled question | `docs/method/TRACK_RECORD_LESSONS.md` (`front-door`) |
| One question, 9% and then 48% | `docs/method/HARNESS.md` (`skill-all`) |
| The betting odds and the review | `docs/reviews/REVIEW_skill_explain.md` (`skill-explain`) |
