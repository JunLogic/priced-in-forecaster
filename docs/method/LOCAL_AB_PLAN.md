# Does the repair of the copied numbers make the local model forecast better?

Written on 24 December 2026, **before any run and before the repaired version was finished**. The result will be a SMOKE result (a small first check).

## Why
In 9 of the 10 forecasts of the Asia brief, `qwen3:30b-a3b` gave its first piece of evidence exactly the numbers of the example in its instructions (0.3 and 0.5). Sonnet
did so in 0 of 28. harness-v0.4.7 takes the numbers out of the example and adds checks (a reason must agree with its own direction; a chosen market must say how it bears on
the question). It was written without seeing these 36 questions.

## The questions
`eval/method_v1/local_ab/tasks.json`, SHA-256 `c4871acaf36201de635941dd55a63125a8a24302a93ba048f783577c70b6d3a6`: 36 Kalshi questions of the snapshot `20261222T173006Z`, 12 each of politics, geopolitics and economics, one per
series. Left out by code: everything the live experiment holds, all earlier banks with A5, the demos, the track record, and the D-54 list. Two questions are about the same French election; they count as one cluster
(`clusters.json`). The question's own price is hidden.

## The arms (all `qwen3:30b-a3b` on this PC, news from our own index, no web, one judge run)
| Name | Code |
|---|---|
| `v03` | harness-v0.3 (benchmark arm `L30+M`), checkout 65ab424 |
| `v046` | harness-v0.4.6 (`V4L30+M`), checkout 65ab424 |
| `v047` | harness-v0.4.7 (`V4L30+M`), checkout 5ab8589, written here at 01:40 on 24 December before the first run. It was built without sight of these questions |

Question by question, all three arms in turn, each arm first equally often. `scripts/method/local_ab.py`. No question is run twice.

## The score, fixed now
Distance to the hidden price: KL first, Brier second, lower is better. Pairs of questions where both arms gave a number; 95% interval by drawing whole clusters 10,000 times.

1. **Main comparison: v047 minus v046.** "The repair helped" only if the whole KL interval is below 0. "It hurt" if it is wholly above 0, or if v0.4.7 gives a valid forecast on at least 4 questions
   fewer. Otherwise: "no clear difference".
2. Second, described and not claimed: v047 minus v03, and v046 minus v03; and all of it on the questions where both arms were valid.
3. Also reported: how often the first used item is exactly 0.3 with 0.5, in each arm.

With 36 questions only a difference of about 0.07 KL or more will show. The questions are used up afterwards: nobody may tune on them and then report them again.
