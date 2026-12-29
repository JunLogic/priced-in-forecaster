# A question split by scenarios: P(X|A) P(A) + P(X|B) P(B) (A13, step 4)

**State, 25 December 2026: built, unit-tested, opt-in. It has not been tested on real questions**, and the default forecaster is unchanged. It is never used in a frozen comparison.

## What it does
Sometimes one big unknown decides most of a question. "Will Albanese be the next prime minister?" hangs on who wins the election. Then it is natural to ask: how likely is each winner, and how likely is Yes if that one wins?

    P(Yes) = P(Labor wins) x P(Yes if Labor wins) + P(anything else) x P(Yes if not)

| Step | Who | What |
|---|---|---|
| 1 | code | finds Kalshi events near the question in which at most one outcome can happen, and whose prices add up to 85 to 125%. An event that holds the question's own market is left out whole; code looks for that market again in the snapshot at hand. Closed events, and events in which outcomes without a usable price carry more than 10%, are left out too |
| 2 | model, without prices | picks one of them, or none, and groups its outcomes into one to three scenarios |
| 3 | code | reads the prices. What is not named, has no usable price, is not listed, or "none of them" becomes "anything else", so the scenarios add up to 100%. If the prices already reach 100%, nothing is left for outcomes without a price: they count as 0%, and the page names them |
| 4 | model, three times | says how likely Yes is **if** each scenario happens, with a reason. It gets the date and the rule of the unknown, but neither the chances of the scenarios nor our forecast. News that quotes betting prices is left out. All three answers must be valid, and the middle one counts |
| 5 | code | multiplies, adds, and writes a page beside the finished forecast |

**Why the scenarios cannot overlap:** they are groups of outcomes of one event that has at most one winner, and an outcome may stand in one group only. A model that promises "these don't overlap" is not asked.

## Limits
- Few questions have such an event. For most the right answer is "none".
- Prices of unlikely outcomes are often too high, because nobody trades cents. Scaling to 100% spreads that over all of them.
- The chance of Yes inside a scenario is the model's judgement. No count of past cases and no price stands behind it.
- The price of a scenario and the finished forecast may rest on the same news. That is no fault here, since they are not multiplied together, but the two forecasts are not independent.
- The unknown may be settled after the question's last day. The chance of a scenario is then "ever", not "in time". The judge is asked to allow for that, and the page shows both dates. That is a judgement, not a calculation.
- A stored answer holds for one question, one snapshot and the markets behind its ids. For anything else it is refused.
- The market's date is the end of trading; it can be settled later. In about one event in six some listed outcomes have no quotes at all: they are named, but nobody knows how much they carry.
- For a chain it also avoids the fault of `LINK_MARKET.md`: the condition is part of the scenario.
- Before it may become the default it needs a frozen test on fresh questions that have such an event.

## Commands
```
py -m implied.method.harness.scenarios offer <folder> --snapshot DIR
py -m implied.method.harness.scenarios ask <folder> --snapshot DIR --model claude
py -m implied.method.harness.scenarios apply <folder> --snapshot DIR --answer answer.json
```

## Review, 25 December 2026
A fresh reviewer found the first version NOT CLEAR: five MUST points. A stored answer could land on the wrong outcomes; outcomes without a price vanished in silence; dates and rules were not given to the judge; the question's own market could be offered when the first run was allowed to see its price; and the tests did not check the scaling by value. They and the nine smaller points are repaired in v2. The same reviewer then read it again: CLEAR, with nine small remarks; those that can put a wrong word on a page are repaired too.
Of 47 single faults put into the code, the tests now catch 45 (the first version: 13 of 25). One of the other two no longer fits the code; the other takes away a second search for the hidden market, which has no test of its own.

## First try with a model: what is asked, written down before the calls
**Question:** does Sonnet fill in the form as meant? One forecast, Albanese (39% step by step), at most 6 calls. This can show faults of the form, not whether scenarios forecast better.
Looked at: does it choose the election; are the three answers valid without a correction; do they lie within 15 points of each other per scenario; does a reason contradict its number? The page is shown as an experiment whatever the number is.

**What came out (25 December 2026, `claude-sonnet-5-6`, 4 calls, no correction needed).** It chose "Australian House election winner?" and made two scenarios.
| Scenario | Chance (price, scaled) | Yes if it happens: three answers | Share |
|---|---:|---|---:|
| Labor wins the election | 46.5% | 85, **87**, 88% | 40 points |
| Another party wins | 53.5% | 2, **2**, 3% | 1 point |

Together 42% (41 to 43% with the lowest and highest answers), against 39% step by step. The answers were valid, within 3 points of each other, and no reason contradicts its number. So the form works on this question.
It is one question chosen because it fits, and nobody knows the outcome: this says nothing about whether scenarios forecast better.
It lands where `LINK_MARKET.md` puts the answer "much more likely" (42%), which repairs the same fault in another way.

## Second try, with v2: what is asked, written down before the calls
**Why again:** the review changed both prompts (date and rule of the unknown), and the example page should come from the code that is there. The same question, Albanese, 4 to 8 calls. The new answer replaces the page whatever the number is; the first one stays in the table above.
**Question:** is the form still filled in as meant, and does a reason say something about the dates? (The market can be settled as late as 30 September 2029, the question ends on 31 December 2028.) Nothing about accuracy.

**What came out** (`claude-sonnet-5-6`, 5 calls, one of them a correction): 42% again (39 to 43%). Labor 46.5%, Yes if so 83, **89**, 90%; Coalition or One Nation 52.6%, 1, **1**, 2%; anything else 0.9%, 32, **35**, 40%.
The form was filled in as meant. No reason mentions the dates, so the judge either found them harmless here (the election is due by the middle of 2028) or did not use them; we cannot tell which.
The page showed a fault of the code: "anything else" also listed "none of these", which the same page counted as 0%. Repaired; the fault moved the number by less than a point.

## Third try: the same question, once more after that repair (written before the calls)
4 to 8 calls. Only to have a page that agrees with the code. It replaces the page whatever the number is. No further tries on this question.

**What came out** (`claude-sonnet-5-6`, 4 calls): 41% (41 to 42%). Labor 46.5%, Yes if so **86**, 86, 88%; another party 53.5%, 2, **2**, 2%. This is the page in `DEMO/scenarios_albanese.html`.
Three tries gave 42, 42 and 41%, against 39% step by step. That they lie close together shows that the form is steady on this question, and nothing more.
