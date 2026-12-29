# What if? Scenario switches and a map of linked questions

One self-contained page built from five finished reports. Status: **implemented and tested against its own arithmetic. Not tested on
outcomes**: no question has ended, and every strength and link marked "our assumption" was written by an AI assistant, not estimated.

    python -m implied.method.whatif --out E:\priced-in-pc\DEMO\what_if.html          # rebuild (needs only the repo)
    python -m implied.method.whatif --out ... --reports E:\priced-in-pc\DEMO\forecasts_v04   # first read the reports again (read only)
    pytest tests/method/test_whatif.py                                                # Python, brute force, and the page's JavaScript

Files in `src/implied/method/whatif/`: `forecasts.json` (numbers and names copied from the reports by `extract`), `scenarios.json`,
`links.json`, `model.py` (arithmetic, checks, the same arithmetic in JavaScript), `page.py` (words and look).
The page's "Read the full report" links work only while it sits next to `forecasts_v04`.

## Part 1: a scenario
A scenario is a list of changes to the report's sum:

| op | what it does | use it when |
|---|---|---|
| `settle` part to yes/no | the part is 1 or 0 and all evidence about it stops counting | the question's rules decide it (`kind: logic`) |
| `keep` 0 or a share of a step | the step is taken out or weakened | the scenario makes its fact untrue, or states the same fact |
| `push` part by a strength | adds log-odds; one of the 9 stops the reader can pick | our judgement of what the event means |
| `restart` part from a chance, `drops` steps | a new starting point | the old comparison no longer applies |

* `kind: logic` may only settle, and its `rule` must be quoted word for word from the question or a step. `kind: assumption` has exactly one number, and the reader can move it.
* **Nothing is counted twice.** A known part drops its evidence. A failed step of a chain makes the answer No. Two scenarios that take out the same step take it out once (the smaller `keep` wins). `once_with` marks
  two scenarios that are partly the same news: only the stronger push counts.
* **Refused with a reason**: a pair in `not_with`, opposite answers for one part, two new starting points for one part.
* Otherwise pushes add up in log-odds. That assumes that the two events are separate reasons.
* The page also shows the largest chance the scenario can have today: with P(Q) = q and P(Q if S) = x, P(S) is at most q/x (or (1-q)/(1-x)), because P(Q if not S) must stay between 0 and 1.

## Part 2: the map
Eight yes/no nodes: the five questions and three events behind them (a Taiwan crisis, 5%, assumed; Labor wins, 49.5%, the market price in the Albanese report; the congress
meets in 2027, 97%, assumed). Two layers: parents, which are independent of each other, and children with one or two parents.

* A link states P(B if A) and P(B if not A), rounded. `build_net` refuses it when P(A) P(B if A) + P(not A) P(B if not A) misses P(B) by more than half a point, and then uses the exact numbers.
* An assumed link takes P(B if A) from the scenario of the same name in Part 1, so the two parts of the page agree; P(B if not A) follows. A link by rule has P(B if not A) = 0.
* Two parents (the China question): both events together get the number Part 1 gives when both are on. The other three cells follow from the headline numbers.
* The update adds up the whole joint table (256 worlds), so it is exact; the tests compare it with a separately written brute force.
* A reader may move a link; the second number is solved again, and a value that contradicts the cards is refused. Answers that cannot all be true are refused too.
* A link is not a claim about causes. The page says so, and marks a move against the direction of the reason as "a clue, not an effect".

## Weak points
The strengths are guesses on a word scale. The 5% for a Taiwan crisis is a round number, and the submarine and trade links lean on it. Parents are taken to be independent, so a Taiwan crisis does not move
Darwin Port. A Part 1 slider does not change the map. The reports' own numbers are untested forecasts.

## Adding a scenario or a link
Edit the JSON, run the test, rebuild. The checks name what is wrong. No reason, no link.
