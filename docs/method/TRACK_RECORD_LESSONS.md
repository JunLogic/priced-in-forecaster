# What settled questions have taught us

One entry for each settled question of the frozen batch `tr-20261221`, written from the stored forecast after the answer was known. These are lessons to test, not proof: one question is one case.
Nothing here may be used to tune the forecaster on this batch.

## 1. `KXAIMILLENNIUM-29-27JAN01`: will any AI lab solve a Millennium Prize Problem before 2027?
Settled **Yes** on 22 December 2026. Sonnet 5%, Qwen 21%, the hidden market price 94.5% (forecasts of 21 December, harness-v0.2).

- **The news was found.** Sonnet's own search showed that OpenAI had posted a proof of the rank part of the Birch and Swinnerton-Dyer conjecture on 19 December. It counted that as +0.6 (strongly Yes).
- **It misjudged how fast the rules could be met.** The rules want a journal, a recognised body or two Source Agencies; a preprint alone does not count, and no prize is needed. "Not verified, about two years of scrutiny" counted -1.1, although reports by
  two named news agencies would be enough. (A first version of this note said that Sonnet had read the question more strictly than its rules. A reviewer checked the stored rules: that was wrong.)
- **Two other markets were read as if they asked the same.** "A prize is awarded" (1%) and "Anthropic announces a solution" (7.5%) counted -0.5 and -0.9. The first is a stricter question and the second is about one lab only: each can sit near zero while the answer is Yes.
- **A sign of trouble was seen and set aside.** "All remaining problems solved before 2028" stood at 43%. Sonnet wrote that this was "hard to square with the other prices" and gave it no weight.
- Qwen saw only general headlines, and made the same mistake with the two markets.

**To test on fresh questions** (not built):
1. A market on a *stricter* or *narrower* event gives a floor, not a push towards No. harness-v0.4.10 has part of this: a market that makes a step less likely no longer sets a limit. The case "stricter version of our own question" should be checked.
2. Ask first: "Which is the easiest way in the rules to a Yes, and how fast can it happen?"
