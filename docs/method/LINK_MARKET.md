# When a link of a chain starts from a market that ignores the link before it (A14)

**State, 24 December 2026: built, unit-tested, opt-in. It has not been tested on real questions.** The default forecaster is unchanged.
It is not in the big comparison (`big-compare`), whose forecaster has this fault: a known limit to name when that result is written up.

## The fault
A chain multiplies P(A) x P(B given A). That is right and needs no extra term. But when link B starts from a market, the market usually asks "will B happen?", without A. Its price is P(B), and the
forecaster used it as P(B given A). The report says so in one sentence; the arithmetic did nothing about it.

## The repair
The market's price is an average of two worlds:

    P(B) = P(A) x P(B given A) + (1 - P(A)) x P(B given not A)

The model says in words how much A changes B ("slightly", "somewhat", "much", "very much"), which way, and why. Each word is a distance in log-odds between the two worlds (0.2, 0.5, 1.0, 1.75; our choice, not measured). Code solves
for P(B given A), so the two worlds still average to the market's price. "No difference" gives today's number. "Cannot happen without it" is an answer too, and is refused if the price does not fit.

## What it does to the forecasts that we have
Four finished forecasts have such a link: these two, and two of the Asia brief from the small local model (beef quota, Xi and Takaichi), which are not good enough to show anyway:

| Question | Link | Today | No difference | Slightly | Somewhat | Much | Very much |
|---|---|---:|---:|---:|---:|---:|---:|
| Will Albanese be the next prime minister? | Labor wins, if he still leads (market 49.5%) | 39% | 39% | 40% | 40% | 42% | 45% |
| Will Eisenkot leave office in time? | he leaves, if he has taken office (market 33%) | 9% | 9% | 9% | 9% | 9% | 9% |

The columns assume that the step is **more** likely when the earlier one happens. The other direction lowers the forecast by about as much. In the second row the earlier link is 99.6% certain, so there is almost nothing to repair.

## First try with a model (SMOKE, no result)
The local model (qwen3:30b-a3b) answered three times for each of the two forecasts: 6 of 6 answers had the right form, and every new forecast passed the checks. Albanese: "somewhat", "much" and "somewhat more likely" (39% became 40, 42 and 40%).
Eisenkot: "more likely", "less likely" and "no difference", so it does not know. Its reasons are weak and partly circular ("due to continuity of leadership"). Use a stronger model for a real test, and ask more than once.

## Rules
- It works on a finished forecast and writes a second one into `<folder>/link_market`. The first stays as it is. If this code does not reproduce the stored number exactly, it stops.
- P(A) is the finished chance of all links before B. The evidence of B is added afterwards, as before.
- **Prices among the evidence** were weighed against the old start. From the new one each pushes as hard as before, but not past the chance it points to. So it can count less, or no longer; the page says so. So "more likely" never ends below today's chance of that link, and "less likely" never above it. (With two or more prices on one link, their shares can turn it round; then the answer is refused. A stronger word can still end slightly below a weaker one in that case.)
- **The report shows the range**: where the link could start, and where the whole forecast could end, with every other answer. It also says that the size of each word is our own choice.
- A reason that only speaks of "less likely" beside the answer "more likely" (or the reverse) is refused. That catches only these plain words, not "unlikely" or "less probable". No model is asked if the first run had seen odds on the question.
- A new answer never overwrites an earlier one (`link_market-1`, `-2`, ...). If the new forecast fails the checks, the command says so and ends with an error.
- The model must not use evidence that is already counted as its reason. Code cannot check that; a reader has to.
- Before it may become the default: a frozen test on fresh questions with such a link. They are rare (1 of 15 in A5), so such a test needs many questions.

## Commands
```
py -m implied.method.harness.link_market scan <folder>
py -m implied.method.harness.link_market apply <folder> --answer answer.json
py -m implied.method.harness.link_market ask <folder> --model ollama:qwen3:30b-a3b
```
