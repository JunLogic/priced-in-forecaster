# Two readers, two sets of evidence: the result (exploratory, scored once on 27 December 2026)

**We could not show that Sonnet reads better than a small local model.** On 41 questions no clear difference between the two readers was found, on either set of evidence. What did show: Sonnet came nearer to the market price with the evidence that Sonnet had searched for than with the evidence our code had collected.

By the plan (`TWO_READERS_PLAN.md`, fixed before the first answer) this pattern is neither "reading matters" nor "the evidence helps both". So we describe it and claim nothing. The questions had been used before, and the yardstick is a market price, not the outcome.

## In five sentences
1. Sonnet and the small model qwen3:8b read the same evidence on 41 questions, once collected by our code and once found by Sonnet.
2. We could not show that either of them is the better reader.
3. With evidence that Sonnet had found, Sonnet came 0.159 nearer to the market price than with our code's evidence (95% interval: 0.009 to 0.368); for the small model the same step was 0.030 and could be chance.
4. This fits the idea that finding evidence matters, but it does not prove it, because Sonnet may simply cope better with evidence it chose and worded itself.
5. The test is small and the questions were used before, so it can suggest a next question and cannot settle this one.

## The four cells: average distance to the hidden price (KL, lower is nearer)
41 questions in 37 groups. 95% intervals from 10,000 draws of whole groups.

| | Evidence P (built by code) | Evidence S (found by Sonnet) |
|---|---:|---:|
| **Sonnet** reads | 0.314 [0.134, 0.535] | 0.155 [0.094, 0.214] |
| **qwen3:8b** reads | 0.194 [0.113, 0.291] | 0.165 [0.100, 0.236] |

The formula alone, which both readers were given as a starting number: 0.252 [0.140, 0.393].

## The eight comparisons
Below 0 means the first one is nearer to the price.

| | KL [95%] | Brier [95%] | By KL |
|---|---:|---:|---|
| Reader gap on P: 8B minus Sonnet | -0.120 [-0.259, +0.001] | -0.011 [-0.040, +0.016] | no clear difference |
| Reader gap on S: 8B minus Sonnet | +0.010 [-0.050, +0.075] | +0.023 [+0.001, +0.046] | no clear difference |
| Evidence gap, Sonnet: P minus S | +0.159 [+0.009, +0.368] | +0.046 [+0.005, +0.100] | nearer with S |
| Evidence gap, 8B: P minus S | +0.030 [-0.044, +0.121] | +0.012 [-0.018, +0.051] | no clear difference |
| Sonnet on P minus the formula | +0.062 [-0.118, +0.228] | -0.010 [-0.063, +0.031] | no clear difference |
| Sonnet on S minus the formula | -0.098 [-0.254, +0.019] | -0.056 [-0.112, -0.014] | no clear difference |
| 8B on P minus the formula | -0.058 [-0.174, -0.000] | -0.021 [-0.063, -0.000] | nearer, only just |
| 8B on S minus the formula | -0.088 [-0.237, +0.022] | -0.034 [-0.090, +0.008] | no clear difference |

**Where the two measures disagree:** by Brier, Sonnet is the nearer reader on its own evidence and beats the formula there; by KL neither is clear. The plan lets KL lead and asks us to report both. With eight comparisons one may look good by luck, and two of the intervals only just miss zero.

## What to know
- **Unusable answers:** Sonnet 0 of 82. qwen3:8b 1 of 41 on P and 6 of 41 on S; there the starting number counted, as the plan says. That pulls the small model towards the formula.
- Sonnet's own evidence is worded by Sonnet, so its advantage there can partly be style. A judge that had met betting odds may also have picked its facts accordingly (see the plan).
- Sonnet was asked in two sessions (31 answers on 26 December, 51 on 27 December), with 83 of at most 95 calls. The instructions and the evidence did not change.
- Sonnet may know more about these cases from its training; that counts here as reading. The shared starting number probably makes all gaps smaller.
- One small model and one large one. Nothing here is about "small models" in general, and nothing is a claim to beat a market.

Stored: `E:\priced-in-pc\_two_readers\score.json` (not in git).
