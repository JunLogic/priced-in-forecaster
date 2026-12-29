# Why does v0.4 explain better but not forecast better?

24 December 2026, Prompt 94. Made from the stored files of A5 only (`docs/method/a5/why.py`); no new forecast. The 15 questions were already
scored, so everything here was found **after** seeing the results. It can suggest a fix. It cannot prove one.

## The short answer
**Three questions cost more than the whole gap. There is no single broken part.** Among the 9 one-part questions without an odds flag, v0.4 is 0.045
further from the hidden price (0.128 against 0.083). Three questions add 0.60 in total; the other six give 0.19 back.

| Question | Price | v0.3 | v0.4 | What went wrong in v0.4 |
|---|---:|---:|---:|---|
| Starbucks drink at least $5.08 | 97% | 72%* | 50% | **It no longer saw the neighbouring price steps.** v0.3 had the prices for $5.10 to $5.13 and drew a (weak) push from one of them. v0.4 only got "between 18% and 100%" from the $5.09 step, and used nothing |
| Will the administration challenge a law in court? | 64% | 70% | 33% | **The count said 0 of 16, so it started at 6%.** The page listed the vetoes but not the lawsuits: the zeros came from the model's memory. Here the Attorney General had already said he would fight the law |
| Wisconsin legalises marijuana | 80% | 88% | 58% | Same start (30%) in both, but **smaller steps**: +1.2 against +2.9 for much the same news |

\* v0.3's Starbucks forecast failed its own checks, so the official comparison left this question out.

## What we tested on the stored numbers

| Idea | Result | Verdict |
|---|---|---|
| The new starting points are better than the broad rate | Start alone, distance to the price: 0.516 (new) against 0.475 (broad). When v0.4 really counted similar cases (8 questions), the start was nearer for 5 and further for 3, one of them by a lot | **Not shown.** Two web counts per question buy a better story, not a clearly better start |
| The steps are too small everywhere | v0.4 moves 1.8 on average, v0.3 2.7. But making all v0.4 steps 1.25 times as large gives only 0.123 instead of 0.128, and 1.5 times 0.127 | **No.** Larger steps help Wisconsin and hurt others |
| v0.3's steps are too large | Three quarters of the size: 0.070 instead of 0.083 | A hint, nothing more |
| Pull small counts towards the broad rate | With the weight of 3 cases 0.121, of 10 cases 0.137 | **No clear gain.** It helps only the lawsuit question |
| Average the two forecasts | 0.085, as good as v0.3 (0.083); on the 8 questions where both were valid 0.050 against 0.065 and 0.075 | **The best-supported idea**, and the usual finding for forecasts made in different ways |
| Too many parts multiplied | Only 2 of the 14 forecasts were chains, one better and one worse than v0.3 | Cannot be judged |

## What this suggests
1. **Two real faults to repair whatever the score says**, because they are wrong and not because they cost points here:
   - a count whose outcomes were *not on the page* must be called weak, may not start below 10% or above 90%, and the report must say that the outcomes come from memory;
   - the neighbouring steps of the same price ladder must reach the judge, as they did in v0.3 (the hidden question itself stays hidden).
2. **One idea to test:** let the three judge runs start from different places (the count, the broad rate, halfway) and take the middle one. That is a cheap form of averaging and costs no extra call.
3. **Do not** change the step sizes on this evidence.

## What limits this
- 9 questions, one snapshot. The three judges of one question differ by up to 17 points among themselves, so gaps of this size also come from luck.
- The yardstick is a price, not the outcome.
- Many ideas were tried on the same 9 numbers. The best of them looks better than it is.

A test needs at least 30 new questions and a rule written before the first run.
