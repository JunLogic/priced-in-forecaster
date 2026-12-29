# The one bounded 30B experiment, January 2027

**Design frozen Thu 24 December 2026 by the architecture chat, on Arjun's approval (23:28).** Not booked. No model call before Arjun has read the final one-page version and says go. A change to anything below needs a new dated version and his yes.

## The question
Does `qwen3:30b-a3b`, reading a fixed set of dated evidence, make a formula's forecast better? If this is not shown, further spending on the local model as a forecaster pauses.

## The arms: the same 100 questions, the same moment
| Arm | What | Role |
|---|---|---|
| A | Formula only | the reference |
| B | Formula + 30B reading the question's own evidence | the candidate |
| C | Formula + 30B reading another question's evidence | diagnostic only: does the model use what it reads? It never decides pass or fail |

- **Formula:** B2, the logistic regression as it was fitted for B5, weights unchanged, no refit. The live version must first give the same numbers as the stored forecasts on stored rows (to 1e-6). B5 is not scored, opened or repeated for this.
- **Known weakness of the reference:** B2 was the best of about twenty numbers looked at after B5. It scored 0.195 there and 0.200 on the earlier questions, the same as always saying 28%.

## Questions
- 100 open Kalshi questions, no sports, one per series, never two about one event; politics, geopolitics and economics as evenly as supply allows; deadline 14 January to 31 March 2027, so that most can be settled in time.
- Drawn by frozen code with seed `local30b-202701` on the day of the run. Left out: everything in the live experiment (sealed parts by its own exclusion code, never by opening them), the track record, all earlier banks, the big comparison, the demos and the D-54 list.
- Fewer than 100 available: stop and ask Arjun. Never fill up with weaker questions.

## Evidence packet (built by code, once, before any model call)
- The question and its rules; up to 5 related market prices by the formula's own rule; up to 10 dated headlines from our news index, first seen in the 60 days before the snapshot. Each item has an id, a source and a date. Nothing later than the snapshot.
- The question's own price, and any market that asks the same, never appears. Prices are stored apart, hashed, and not opened before all runs are finished.
- Every packet has a SHA-256. B and C get no tools and no web.
- C gets the packet of another question of the same topic and another series (fixed shuffle, seed above). The question itself stays the right one.
- **Feasibility gate:** at least 40 of 100 packets must hold a relevant headline or related market by the code's rule, fixed before the draw. Fewer: do not run; the problem is then the evidence, not the model.

## What the model does, and what code does
- The model gives each item a direction (Yes, No, no effect), a strength in words (slight, some, strong) and one sentence why. It never writes a probability. The formula's number is not shown to it. The instructions contain no example values, because this model has copied them before.
- Code turns the words into log-odds (0.2, 0.5, 1.0), adds them, limits the total push to 1.0 either way, and adds it to the formula. The formula already uses the average of related prices, so a market item can count twice; the limit bounds that.
- One call a question, temperature 0, fixed seed, model digest recorded, 20 minutes at most. One second try for a technical fault or an unreadable answer, the same in B and C.

## All checks (a forecast passes only if every one holds)
Readable in the fixed form; every item judged exactly once and no invented item; only allowed words; a reason for each item that is not "no effect"; every date at or before the snapshot; code's sum reproduced; result between 1% and 99%; no sign of the hidden price in the packet.

## When the model fails
**Fallback, fixed now: the formula's number.** The user sees: "The local model did not give a usable answer. This number comes from the formula alone, so there is no AI explanation." An empty packet is not a failure: the formula's number stands and the page says that no evidence was found. Both are counted and shown.

## The report always shows, for B and C
Questions asked; forecasts produced; forecasts that passed all checks; second tries; fallbacks and why; empty packets; median time.

## Scores, kept apart
1. **Early readout: agreement with the hidden price** at the snapshot. KL, B minus A, on **all 100 questions with the fallback in place**. 95% interval, whole clusters drawn 10,000 times. Brier distance beside it, for description.
2. **Outcomes.** Settled answers are logged as they come, with a monthly count. One scored look on Monday 5 April 2027: Brier, B minus A, on all settled questions, fallback included. No decision from the monthly counts.
3. **Diagnostic:** B minus C, and how often B and C give the same strengths.
Passing checks is validation, not accuracy. Agreement with a price is not accuracy either. Whether people find the explanation useful is not tested here.

## Decision
| Result of the early readout | Decision |
|---|---|
| B closer by 0.05 KL or more, the whole interval below 0, and at least 90 of 100 passed all checks | Earns **one** further bounded proposal, for Arjun to decide. Not a promotion |
| Anything else, unclear included | **Not promoted. Spending on the local model as a forecaster pauses.** It may still write explanations |

- Promotion to default needs more: the outcome interval below 0 as well. 100 questions will probably not give that, so it would need the further test.
- If B passes but is not better than C, the report says that the gain does not come from reading the evidence, and that belongs in Arjun's decision.
- One run, one early readout, one outcome look. No extra questions, no new prompt, no second model after a look.

## What 100 questions can show (worked out 24 December)
Paired spread, from stored results: 0.19 KL for the 30B against a plain starting rate when its push is limited to 1.0 (20 questions, `scores_skill-bench-1.json`); 0.09 for two similar forecasters (20 questions).
| Spread | Half of the 95% interval | A true gain that is found 8 times in 10 |
|---:|---:|---:|
| 0.09 | 0.018 | 0.026 |
| 0.19 | 0.038 | 0.054 |

Outcomes, simulated from the same 20 questions (spread about 0.13 Brier): with 60 settled, half of the interval is about 0.034, and only a true gain of about 0.05 is found 8 times in 10. That is large. The clusters make all of this a little worse. The estimates rest on 20 questions and another reference than B2.
**Why 0.05:** about what adding market prices gave a model in our 287-question study (0.047), and about what this test can find.

## Order and stops
1. Build and test with a stand-in model: no GPU, no Claude forecast runs. Supply check on a current snapshot, then thrown away.
2. A fresh reviewer writes CLEAR on the commit that freezes code, prompt, formula, checks and exclusions.
3. The final one-page version goes to Arjun: the real supply, the gate's estimate, the run time. **He says go, or not.**
4. Only then the GPU queue. Proposed: Wed 6 January 16:00 to Fri 8 January 10:00, about 14 hours of work, between live runs, which always come first. Three thrown-away questions first, as a technical check.
5. Draw, build and hash the packets, commit, then run B, then C, then score once.

Unchanged by this: the live experiment's rules as written, B5 closed, model training paused.
