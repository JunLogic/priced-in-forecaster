# One fact under several names

**Status: implemented and unit-tested, opt-in. Tried on 14 stored forecasts: it finds what two readers found who had not seen its answers (below). Whether it makes forecasts more accurate is not tested.**
Code: `src/implied/method/harness/one_fact.py`. Tests: `tests/method/test_one_fact.py`.

## The fault
The judge weighs each report by itself and the pushes are added. If three outlets report that the same quota will fill early, the fact pushes three times. The judge is told not to do that, and still does: a fresh reader described it on five of the ten pages of the Asia brief, clearly on four of them.

## The repair
A model that did not write the forecast sees the list of what was counted, without the sizes and without the result. It says only which items rest on one fact and what each further one still adds. It does see the sentence about the starting point, with its number.

| Answer | What the further item keeps of its push |
|---|---:|
| nothing | 0 |
| a little | a quarter |
| half | half |

Code does the sums. The strongest item of a group keeps its full push. No push grows or changes direction, and each repeat ends at exactly its share of what it counted before; if the sums would give anything else, the forecast stays as it was. The new forecast can fail a check that the first one passed (2 of 819 random trials); it is then written and marked "not valid". When all pushes go one way, the chance moves back towards its starting point; with pushes on both sides it can also pass it. The first forecast is left as it is; the second one stands beside it in `one_fact/`, and each step that counts less says why. The shares 0, 1/4 and 1/2 are our own choice and are not measured, so this is not "every fact counted once": a repeat still counts a little. If the strongest item is not the one the model named, code puts it first, and the report then shows the shared fact instead of the model's sentence.

It is not asked when the first run, or its count of past cases, had seen odds, or when its reasons name a hidden market. A session whose searches nobody checked is let through.

Not covered: one past case counted under two rules in the starting point (the two military commissions), and one fact used in two different parts of a chain.

## The trial, written down before the first call (25 December 2026)
**Question:** does the second look find what an independent reader finds, and does it leave sound forecasts alone?
**What it runs on:** the 15 finished forecasts in `DEMO` (ten of the Asia brief, five others). Sonnet, one call each and at most one repair: 15 to 30 calls. None is a question of the live experiment.
**Yardstick:** two readers who do not see its answers. The reader of 25 December named the military commission, beef, Taiwan and Blackwell. A second reader makes a list of their own tonight, before they or we see the answers of the second look.
**It works if** it finds a double count in at least 3 of those 4, and at most a third of its groups are ones that neither reader named and that we, reading the items, find wrong.
**What it cannot show:** that the new numbers are nearer to the truth. No outcome is known. 15 forecasts are few, and all were written by one model.

## What came out (25 December 2026)
**It works by the rule above: it found the double count in 4 of 4, and at most one or two of its 13 groups are doubtful (a third would have been allowed).** 14 Sonnet calls, no repair needed. The fifteenth forecast, Li Qiang, was not asked, because its reasons may hold the hidden price.

It named 13 groups in 11 forecasts and left three forecasts alone (Albanese, China's growth target, Solomon Islands). The second reader, whose list was closed before we opened the answers, names 11 of the 13 as well, though not always with the same members. **They were not fully independent:** the pages they read already printed what the first reader had found, so for five of the eleven (commission, beef, Taiwan's quiet year, Blackwell, Xi and Takaichi) this is no fresh confirmation; for six it is.
The other two: the end of China's old trade measures and the better mood of 4 December (a fair reading), and the delayed arms sale and the expected meeting of the leaders (doubtful: a fresh reviewer noted that the scholar in the first item speaks of the Party Congress).

| Forecast | First | Repeats count less | The shared fact |
|---|---:|---:|---|
| Beef quota | 79% | 51% | everybody expects the same rush in January |
| Military commission | 14% | 27% | the empty seats are not being filled |
| Xi and Takaichi | 22% | 27% | one quarrel |
| Taiwan exercise | 22% | 26% | one quiet year; the leaders' diplomacy |
| Undersea drones | 31% | 28% | one promise for 2027 |
| AUKUS submarine | 94% | 91% | one official plan |
| Rare earths | 10% | 12% | the truce; the leaders' meetings |
| South China Sea code | 7% | 9% | the same open points |
| Blackwell chips | 3% | 4% | one bill |
| China trade measure | 7% | 8% | the repair of relations |
| Darwin Port | 10% | 10% | one arbitration |

**What it missed.** The second reader also names overlaps in China's growth target (small, partly cancelling), Solomon Islands (small), further members of groups it found (the arbitration in Darwin Port's first step, for example), a weak overlap in the China trade forecast, and Albanese (the polls stand in the market price where the sum starts). The last kind is outside its reach: it compares steps with steps, never with the starting point.

**What this does not show.** Nobody knows yet whether 51% is nearer to the truth than 79%. The readers and the second look are all AI models, so they may share a blind spot. The stored forecasts keep their numbers; nothing in the harness uses the second look by itself.

**After the trial** a fresh reviewer found gaps in the code that the 14 forecasts had not met: an item that had been left out could come back, and a capped price kept its cap whatever the share. Both are repaired with tests. The 14 stored answers give the same numbers with the repaired code. The prompt did not change.
