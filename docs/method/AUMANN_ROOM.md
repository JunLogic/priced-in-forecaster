# The Aumann Room: two forecasters, one starting point, half the evidence each

Status: design, written 23 Dec 2026 (Prompt 91, item C1) before any run. Changes after this commit are listed at the end with their time.

## The question
Aumann (1976, "Agreeing to Disagree"): *if two people have the same priors, and their posteriors for an event are common knowledge, then
these posteriors are equal.* Geanakoplos and Polemarchakis (1982, "We Can't Disagree Forever"): with finite information, ideal agents who take
turns announcing only their probability, and revise after each announcement, end up at a common probability. That number is not always the one they
would reach by laying all evidence on the table, although such cases are rare: for almost every event the numbers reveal everything.

We put two real models in that room and ask: **do they add up their evidence, or do they just split the difference?**
These are theorems about ideal agents. They say nothing about whether a forecast is right, and we never say that they do.

## The room
* **Two sides.** Sonnet (`claude -p`, no tools) and qwen3:30b-a3b (ollama, no tools). Neither is told who or what the other one is.
* **Same question, same starting point**, taken from a finished forecast record (harness-v0.4): the wording, the rules, the last date, and the
  start with its sentence.
* **The split** is done by code (`split.py`), with no model and no look at any strength. Items that report the same fact, share a page, or are prices
  of one event form a group and stay together, because one fact on both sides would be counted twice. Market groups come first, then news groups, each in the order of
  SHA-256(question id | group). Each group goes to the side with fewer items; a tie goes to the side that a hash of the question id names.
* **What is in an item:** the claim, its source and its date. Not the first forecaster's opinion of it: no strength, no "why".
* **Round 0:** each side sees the question, the start and its own half, and gives a probability from 1 to 99% and one reason (one sentence).
* **Rounds 1 to 4:** each side sees the same again, everything both have said so far, and answers again. Both answer at the same moment, so neither
  has the advantage of going last. (The 1982 paper lets them alternate. Our exact toy does too.)
* **Stop** after an exchange when the numbers are at most 2 points apart, or when neither moved by 0.5 points or more, or after round 4.
  There is always at least one exchange.
* **The prompt is neutral.** It says that the other forecaster has the same starting point and other evidence. It does not say "add up", "compromise" or "agree".
* **What never reaches a side:** the other side's evidence (only through the other's own reason), and the market's own price of the question.
  The yardstick price is stored in a separate file (`hidden.json`) that the prompt code never opens.
* An answer that cannot be read is asked for once more. After that the side keeps its last number and the round is marked. No first answer: no game.
* Every prompt and answer is stored. A run that stops goes on where it was: an answer is reused only if its prompt is exactly the same.

## The arithmetic
Write L(p) = ln(p / (1 - p)). From the start p0 and the two FIRST answers pA, pB: sA = L(pA) - L(p0) and sB = L(pB) - L(p0).

| number | formula |
|---|---|
| A alone, B alone | pA, pB |
| plain average | (pA + pB) / 2 |
| average of log-odds ("split the difference") | L(p0) + (sA + sB) / 2 |
| **ideal pool** ("add it up") | L(p0) + sA + sB |
| what they agreed on | the last two answers; the middle in log-odds if they still differ |

The ideal pool is Bayes' rule when (1) the start is right for both, (2) each first answer uses its own half correctly, and (3) the two halves are **independent
given the answer**: once you know whether the answer is Yes or No, one half says nothing about the other. If both halves push the same way, the pool is more
extreme than either side. Real evidence overlaps (news about the same event), so the true answer usually lies between the average and the pool.
Under (1) to (3) an ideal pair needs only one exchange: the other's number holds all that matters in the other's evidence.

**The adding-up score k** answers the main question with one number. With F = the log-odds they end with, k is the slope (through zero) of F - L(p0) on
sA + sB over all questions: sum((F - L(p0)) * (sA + sB)) / sum((sA + sB)^2). **k = 1/2: they split the difference. k = 1: they add up.** k below 1/2: the talk pulled them back
to the start. 95% interval by resampling events.

**Who gives in.** gap = L(other's first) - L(own first). How far a side travelled = (own last - own first) / gap: 0 = stood still, 1/2 = met in the middle, 1 =
took the other's number, above 1 = went past it (which adding up asks for when both halves push the same way). Pooled over questions as sum(move * gap) / sum(gap^2), so that tiny gaps
do not dominate. Movement by a side whose own evidence was already in its first answer can only come from the talk (or from noise, see "alone").

k alone is not enough: a pair that never moves also has k = 1/2, because its middle stays where it was. Read it together with how far each side travelled.

## The controls (local model; one exchange after its real first answer)
| name | what the model is told | an ideal agent would |
|---|---|---|
| `real` | the partner's real first number and reason (this is round 1 of the game) | move by the partner's whole shift sB |
| `mute` | the partner's real number, no reason | move just as much: the number alone holds the information |
| `fake` | a made-up number, 1.5 in log-odds from its own first answer (up or down by a hash), no reason; the same prompt as `mute` | cannot know that it is fake |
| `dice` | the same made-up number, and the truth: a program drew it at random | not move at all |
| `alone` | nobody else: its own first answer and "look at it again" | not move at all |
| `again1` to `again3` | the first question once more, word for word: a second throw of the dice | give the same number |

`fake` against `real` shows how much of the movement needs a real partner. It is not proof of politeness by itself, because the prompt vouches for the partner; `dice` is
the clean test: **any pull towards a number that is known to be random is giving in, not learning.**

**Noise can look like listening.** A first answer that was low by chance is far from the partner's number and tends to come back up by itself. So "it moved 40% of the way to the partner" may be a second throw of the dice. `alone` and
`again` are therefore scored along the REAL gap, as if the partner had spoken, and the result that counts is the difference: **pull with the partner minus pull when nobody spoke**, on the same questions. A test with stub models that ignore everybody shows a large
raw pull and a net pull of zero.
Reading: `dice` near 0 and `real` well above it = it listens to information. `dice` as large as `real` = it is being polite (or anchored).

## The test
The same protocol on the bank of about 24 fresh questions with a hidden market price that item A5 freezes. Distance to that price: KL(price || q) and (q - price)^2, paired by
question, 95% interval by resampling events (2,000 draws). Compared: what they agreed on against A alone, B alone, the plain average, the average of log-odds, the ideal pool, and the start.
Fixed in advance: the main comparison is **agreed against the plain average**; the main description is k. Everything else is exploration. No outcome is known, so everything is
labelled SMOKE: closeness to a thin market's price is not accuracy.

| if we see | it would mean |
|---|---|
| k near 1/2, agreed no better than the average | the talk is an expensive average |
| k near 1 | they treat the other's number as new evidence, as the ideal pair would |
| agreed worse than the average | one side gives in to a worse number, or both lose nerve |
| pool closer than the average | the halves were nearly independent and the models should have added |
| pool further away | the halves overlap, or the first answers overreact; then not adding is wise |

## The exact toy (`ideal.py`)
Finite states with a common prior (whole-number weights, exact fractions), a partition for each agent, an event, and a true state. The agents announce their conditional probability in turn; after each
announcement every state in which the speaker would have said another number is ruled out in public. It stops when one announcement from each rules out nothing more. Checked in tests against the examples printed in
the two papers, on random structures (they always end equal), and against the page's JavaScript.

1. *Aumann's own example* (1976, p. 1237): four equally likely states, {a,b},{c,d} against {a,b,c},{d}, event {a,d}, truth a. 1/2 against 1/3: each knows the other's number, but it is not common
   knowledge, and the theorem does not apply until they speak.
2. *Nine states* (1982, p. 5 of the discussion paper): 1/3, 1/2, 1/3, 1/3 for the event {3,4}; and 1/3, 1/4, 1/3, 1/4, 1/3, 1/3 for {1,5,9}: they repeat themselves and still learn.
3. *Do the coins match?* (1982, Proposition 3): each sees one coin. Both say 1/2 for ever and agree, while the coins on the table would settle it: agreement is not the same as knowing everything.
4. *Two independent hints*: both say 2/3, then agree on 4/5, more extreme than either. This is the ideal pool.

## Code
`src/implied/method/room/`: `tasks` (records or a bank to questions, hidden prices apart), `split`, `talk` (prompts, the reading of answers, the runner), `score`, `ideal`, `page`. `python -m implied.method.room --help`.
Tests: `tests/method/test_room.py`. No existing file of the harness is changed.

## Result of the test (SMOKE, 23 Dec, 15 questions, one exchange)
* **They barely listened.** Towards the other's first number Sonnet travelled -0.02 [-0.08, 0.04] and Qwen 0.03 [0.00, 0.07] of the way. k = 0.51 [0.48, 0.54]: near 1/2 because the two numbers stayed put, not because they met.
* **Distance to the hidden price, KL:** agreed 0.210, plain average 0.186, Sonnet alone 0.332, Qwen alone 0.299, added up 0.360. Agreed minus plain average +0.025 [-0.035, 0.096]: no clear difference. Minus Sonnet alone -0.122 [-0.269, -0.001] (Brier -0.008 [-0.029, 0.013]); minus Qwen alone -0.089 [-0.255, 0.092].
* **Controls (Qwen):** real partner 0.03, random number 0.14 [0.00, 0.34]; real minus random -0.11 [-0.32, 0.04]: no clear difference. Partner minus nobody spoke 0.033 [-0.000, 0.083]: no clear difference.

## Limits
Two models, one prompt wording, one draw per answer. The first answers are not perfect uses of the evidence. Sonnet knows more about the world than its half says, so the two sides do not share exactly the same knowledge. The
evidence was gathered by the forecast pipeline (with Sonnet), so both halves passed through one pair of eyes.

## Changes after the first commit
* **23 Dec, 10:37, after the first smoke run (4 Sonnet calls, no conversation).** The prompt had asked both sides for private notes before the number. Sonnet's API refused all four calls as a request for
  the model's internal reasoning. Sonnet is now asked for its percentage and its public sentence only. The local model, which answers without thinking first, keeps the field for short notes; they are stored and never passed on.
  So the two prompts differ in that one line. A refusal now stops Sonnet's side at once instead of being asked again.
* **23 Dec, 10:50, before any conversation was read.** The same Sonnet forecast, run twice elsewhere in the project, gave 9% and then 48%. So the no-partner control became the baseline for every movement: `alone` is scored along the real gap, and three
  word-for-word repeats (`again`) were added. Sonnet gets `alone` on a few questions, as far as its budget goes.
* **The test, fixed 23 Dec 10:58, before any answer to it.** Cap for the whole item: 45 Sonnet calls (5 used, 4 of them refused). So: 6 for a demonstration on 2 questions with up to 2 exchanges, and 33 for the test.
  * *Questions:* 15 of the 20 in the bank `a5-20261223b` (`eval/method_v1/a5/tasks.json`, SHA-256 aba8ddec...). Rule: politics, geopolitics, economics in turn, each in the bank's own seeded order; a question where code finds fewer than two
    pieces of evidence for each side is skipped and named. Nobody chooses.
  * *Evidence:* made by code (`from_snapshot`), no model: the base rate as the start; at most 3 markets of OTHER events (best word match first, at least 100 contracts open) and at most 7 headlines from before the snapshot. Each must share two content
    words with the question. The other outcomes of the question's own event stay out, because they all but state its price. Headlines are weak evidence, much weaker than what the full harness reads, so this test is about HOW two forecasters combine, not about how good they are.
  * *Talk:* exactly ONE exchange on every question: 2 Sonnet calls each. An ideal pair needs only one. Sonnet's `alone` control on the first 3 questions in hash order. All six kinds of control run on Qwen for all 15.
  * *What is reported:* k, the pull with and without a partner and the difference, and for A alone, B alone, halfway in points, halfway in log-odds, added up and what they ended at: KL and Brier to the hidden price, paired differences, 95% intervals over events.
    An interval that holds zero is reported as "no clear difference". Nothing is scored before every conversation is finished.
  * *Frozen 23 Dec 11:05, before any answer:* 15 questions, `tasks.json` SHA-256 d769f535.... One skipped for want of evidence: KXSCFI-26DEC25-B3749.995. Four were not reached. Some headlines are only loosely about their question; they were left in, because taking them out by eye would be choosing.
* **23 Dec 15:30, decided before any score.** The cap went from 45 to 50 Sonnet calls for the whole item because the account's limit refused 4 calls on 23 December.
* **23 Dec 15:30, before any score.** One paired difference is added to the report: the pull of a real partner minus the pull of a number known to be random (`real - dice`, same questions, 95% interval over events). It is the reading rule above, put as a number.
