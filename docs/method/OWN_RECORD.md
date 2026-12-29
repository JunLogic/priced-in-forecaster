# The subject's own record (harness-v0.4.13)

## The rule, fixed before any number was looked at
Written on Sunday 27 December 2026, 07:42, and committed before the code existed and before anyone in this session had opened
`_p107_tmp/a5/REPORT.md` or `_p107_tmp/r5/VERDICTS.md`, which show what a rule would do to the Taiwan forecast. What I did know: Arjun's rough count
(5 of 12, about 40%), the old start (18%), the old forecast (9%) and Arjun's own number (65%). The rule may not be changed because of what it does to a number.

**The weight: one half.** The start lies halfway (in log-odds) between the own record and the start that the part would have had without it.
*Why:* the own record is about the right actor but its periods hang together, the broad rate has separate cases but of other actors, nothing we have measured says which is
nearer to the truth, and halfway is what this program already does with every other count that it half trusts, so no new number is chosen.

The weight is the same for every question. It does not grow with the number of periods, and a start with an own record in it is always called rough.

**When there is an own record**
1. The same actor has done the same thing in **at least two** separate periods. Something that never happened or happened once ("the lease was not ended in 11 years") stays refused: that is
   one state that lasts, not a record.
2. The model gives the dates of the acts and the day from which its page lists them all. **Code makes the periods**, not the model: from the day of the forecast backwards, each exactly as long as
   the time that is left, until the list begins. So nobody can choose shorter periods to get more of them, and periods without the act cannot be left out.
3. At least five periods, as for every count.
4. Every date must stand on a page that our program opened itself. If it could not open the page, the record is refused.
5. The list may not begin at the first act (that would make the record look busier than it is).
6. The rate is (k + 1) / (n + 2), as for every count.
7. Two searches with an own record each: halfway between their two rates, then the weight above. Only one of two: that one, with the weight above.
8. Only for parts whose start is weak anyway. A start from a traded market or a firm base rate is never touched.
9. It is for acts that can come at any time. Figures that are published on fixed days, elections and terms are counted as before.

## After the first review (27 December, 08:25)
The reviewer showed that my code did not keep rule 2 and rule 5: the model could begin the list where it liked. In the North Korea trial it began in 2022, although its page lists tests from 1984.
The table of what each beginning does to that forecast (7% to 19%) was known when I wrote the following. I keep the rule as committed, and it makes that number lower, not higher:
- **The record begins where the page's list begins.** The only other beginning allowed is the day on which the actor itself came to be (a leader took office, an agency was founded), because before that there was nobody
  who could act. "It started again then" or "things were different before" is no reason. If the page holds dates from at least five different months before the beginning, the model has to say that they are about something else, or that the actor began there; otherwise the record goes back. The page repeats
  what it said. And the year of the beginning has to stand on a page that was opened (second review).
- The page tells the reader why the record begins there, and names the days at the beginning that fill no whole period, with the acts in them.
- A list can begin long before the actor was able to do the thing (North Korea's list begins in 1984, its first such missile flew in 2017). Then the record looks too quiet. The rule stays, because it was known what a change
  would do to the number; the page warns when five or more periods passed before the first act. **Open question for Arjun:** should a later version begin at the first time that the actor was able to?
- **The beginning is the largest free choice that is left.** In three runs of the same North Korea question (one of them with two searches) the model began in 1984, 2011, 2017 and 2022, each time with a reason, and the record alone then said 11%, 29%, 43% and 55%.
  "The actor began then" was also used for a leader (Kim Jong Un, 2011) although the act is the country's. Code cannot settle that. So the page shows the beginning and its reason for every record that counts, also for the second search's.
- What code cannot check: whether the page's list is complete, and whether what happened on a date was really such an act. The page says so.

## The trial, written down before its runs (27 December 2026)
Question: does the step appear where there is a record, does it stay away where there is none, and what does the reader see? Not: is the forecast better. Six questions, each once with the new
version (three judgements, as always), with the same prices, plan and choice of markets as the stored forecast of the old version, so that only the counts and the judgements are new:

| Question | Expected before the run |
|---|---|
| China: a named exercise around Taiwan by 30 April 2027 | own record |
| North Korea: a launch of an intercontinental ballistic missile by 30 June 2027 (new; also run once with the old version) | own record |
| Xi Jinping and Japan's prime minister: a formal meeting by 31 December 2027 | could go either way |
| Darwin port: the lease ends (the case for which the old rule was made) | none |
| China's growth target for 2027 below 5% | none: a figure that is set once a year |
| China's suspended export controls on rare earths come into force | none; a case of "the other search found none", which was untrue |

## What the trial gave (27 December)
**This is a repair of a visible fault, not evidence that forecasts got better.** Six questions, none of them settled; no interval, because nothing is scored here.
"Old" is harness-v0.4.12 or earlier, "new" v0.4.13. The questions with a record were run again after each review, because the prompt changed; every run is listed.

| Question | Old | New, last run | Start, old to new | Own record in the last run | Earlier runs of the new version |
|---|---|---|---|---|---|
| China announces a named large exercise around Taiwan by 30 April 2027 | 9% | **18%** | 18% to 29% | 5 of 12 periods of about 4 months | 9% (record refused by a fault in our page reader, repaired), 19%, 20% |
| North Korea launches an ICBM by 30 June 2027 | 7% | **16%** | 25% to 30% | 8 of 29 and 8 of 19 periods of about 6 months | 19%, 14% |
| Xi and Japan's prime minister meet formally | 22% | **17%** | 45% to 42% | 10 of 13 periods of about 12 months | 14% (record refused, page could not be opened), 20% |
| Darwin port | 10% | 10% | 15% to 15% | none; two refused counts are shown | not run again |
| China's growth target for 2027 | 42% | 74% | 32% to 63% | none | not run again |
| China's rare earth controls | 10% | 9% | 32% to 21% | none | not run again |

- Where it does not belong it stayed away (Darwin, rare earths, growth target).
- The growth target did not move because of this repair: this time the search found another count of past cases (18 of 28 provinces). One number of ours can swing that much with the count that a search happens to find.
- The last three were run on the code before the first review; their counts do not use the parts that changed since.
- One of the reviewer's points is left for later: in the fold of the periods, "The record begins there" can be read as the year named just before it. The first sentence of the fold has the right day.
- Reviews: `docs/reviews/own_record_review1.md` to `own_record_review4.md`. The verdict CLEAR is for commit f61eab7; later commits on this branch change documents only.
