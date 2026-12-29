# C1 to C5: the registered looks, taken on 23 December 2026

**Tuning data, used to choose a model. Not a test.** 604 tasks from 203 events (1 September to 23 November 2026), market prices as the target.
Decision D-98; review `docs/reviews/REVIEW_qwen_select_s2.md` (CLEAR on `fd8b87b`); one look each, logged in `eval/qwen_train1/tune_looks.log`.

These five small Qwen models learned to imitate market prices. The question was whether they add anything to B, the simple starting blend they were given.

| Model | What it is | Share of the model's correction kept | Gain over B (KL) [95% interval, by event] |
|---|---|---:|---|
| C1 (look of 11 December) | 1.7B, soft target, Kalshi | | +0.0080 [-0.0025, +0.0182] |
| C2 | 1.7B, answers in text | 0.11 | +0.0046 [-0.0053, +0.0141] |
| C3 | 1.7B, soft target, Kalshi and Polymarket | 0.36 | +0.0006 [-0.0001, +0.0013] |
| C4 | 4B, soft target, Kalshi | 0.60 | +0.0108 [-0.0034, +0.0245] |
| C5 | 4B, soft target, Kalshi and Polymarket | 0.59 | +0.0031 [-0.0007, +0.0068] |

- **No model clearly improves on B.** Every interval contains zero. The best of five looks a little better than it is; no correction was registered and none is made.
- **Registered choice: C1.** C4 has the highest average. C1 is within 0.005 of it and smaller, which decides a tie (D-73). C1 also passes the registered futility check (average above zero against B and against v1.2),
  with and without the Fed and count questions of D-74.
- A bigger model (4B against 1.7B) and extra Polymarket rows gave no clear gain either.
- Without shrinking (the model's own answer), C2 is much worse than B (-0.41), because its answers in text are extreme. C4 is slightly worse (-0.008), and C3 and C5 slightly better (+0.002, +0.004); none of these three is clear.
- C3 and C5 fit the share on Kalshi and Polymarket rows together (the literal reading of D-71 and D-73).

**The line closes here (D-81).** The held-out Kalshi cohort was not opened. Passing the futility check would allow that look, but it was not authorised, and with a gain this small it would probably show nothing.
