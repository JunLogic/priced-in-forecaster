# Where does the gap between a small and a large model come from?

Prompt 105, 26 December 2026. The propositions are proved below. The numbers in section 6 are **exploratory**: old forecasts, inside the training months, looked at again.

**In short.** A forecast beats a simple formula only through what the evidence still offers beyond the formula, minus the errors the model makes in reading it. Two models with the same evidence, and no other information about the case, can differ only in those errors. A model that also searches has more evidence, and that is a second, separate source of a gap. **Nothing here proves that a small model cannot match a large one.**

## 1. The setting
A question is drawn at random from some fixed population of questions. All averages E[·] run over that draw **and** over how its still open outcome turns out. So p below is a chance, not the recorded result.
- **Y** is the outcome, 1 or 0. **E** is the evidence: everything the reader is shown, the question's text included.
- **p = P(Y = 1 | E)** is the best possible forecast from that evidence. Nobody knows it.
- **f** is the formula's forecast, fixed by E. **q** is the model's forecast. Both lie between 0 and 1.
- **(A)** Given E, the outcome is independent of everything else that shaped q: the model's weights, the training seed, the chance in its answer.

(A) fails if the weights hold information about *this case* that is not in E and bears on the outcome: a report of the result, later news, facts about these people. Large models plausibly hold more of that. Such knowledge counts as extra evidence (section 4). General knowledge, for example what usually happens to late bills, does not break (A). It is part of "reading", which here means *everything the model makes of the evidence*.

The loss is the Brier score, L(q) = E[(q - Y)²]. Lower is better. The **gain** of q is G = L(f) - L(q).

## 2. Gain = what is left to find, minus reading error
**Proposition 1.** Under (A), G = H - R, with **H = E[(f - p)²]** (what the evidence still offers beyond the formula) and **R = E[(q - p)²]** (the reading error).

*Proof.* Write q - Y = (q - p) + (p - Y) and square: (q - Y)² = (q - p)² + 2(q - p)(p - Y) + (p - Y)². Take the average given E. By (A) the middle term is 2·E[q - p | E]·E[p - Y | E], and E[p - Y | E] = p - p = 0. The last term is p(1 - p). So L(q) = E[p(1 - p)] + R. The formula f is itself a function of E, so in the same way L(f) = E[p(1 - p)] + H. Subtract. ∎

Four consequences:
1. **A ceiling for everyone.** R ≥ 0, so G ≤ H. On average no model of any size can gain more than H from this evidence (on a few questions, luck can). It gains H only if q = p (with probability 1).
2. **Same evidence, two models.** L(q₁) - L(q₂) = R₁ - R₂. They can differ only in reading error.
3. **Reading error has two parts.** With q̄ = E[q | E], the model's average answer to the same evidence, R = E[(q̄ - p)²] + E[Var(q | E)]: a lasting error plus chance. *Proof:* q - p = (q - q̄) + (q̄ - p), and given E the first bracket averages to 0. ∎ If k answers are independent given E and have the same distribution, their mean keeps the first part and has 1/k of the second.
4. **H cannot be observed.** Readers give only lower bounds: H ≥ G for each of them. From above we know only H ≤ L(f). A reader that fails does *not* show that H is small.

## 3. The rule of one half
Let g = q - f be the model's correction to the formula, and assume E[g²] > 0. Define **b = E[g(Y - f)] / E[g²]**, the part of the correction that was deserved.

**Proposition 2.** G = (2b - 1)·E[g²]. So the model beats the formula **exactly when b > 1/2**. Among the forecasts f + λg, the best is λ = b, and it gains b²·E[g²].

*Proof.* (f + λg - Y)² = (f - Y)² - 2λg(Y - f) + λ²g². Averaging, f + λg gains 2λE[g(Y - f)] - λ²E[g²] = (2λb - λ²)·E[g²] = (b² - (λ - b)²)·E[g²]. This is largest at λ = b, with value b²E[g²]. At λ = 1 it is (2b - 1)E[g²]. ∎

- This needs neither (A) nor p. On a data set, with averages over its rows, it is an exact identity. So "b above 1/2" and "the gain is above 0" are **one finding, not two**.
- If b lies between 0 and 1, f + bg lies between f and q and is a valid probability. If b < 0, the correction points the wrong way on average, and among multiples λ ≥ 0 the best is none at all.
- b is a slope, not a true share: it can lie below 0 or above 1.
- A b worked out and used on the same questions flatters itself. It must be fixed on earlier questions.

**What decides b.** Assume (A) and H > 0. Let s = √E[g²] be the typical size of the correction, and c = E[g(p - f)] / (s√H) its direction: 1 is perfect, 0 is useless. By (A), E[g(Y - f)] = E[g(p - f)], so b = c√H / s and

**G = 2c·s·√H - s².**

The model wins when 0 < s < 2c√H. By the Cauchy-Schwarz inequality c ≤ 1. The best shrinkage gains b²s² = c²H, so for every reader **H ≥ b²·E[g²]**, a second lower bound. A model can thus lose in three ways: little is left to find (H), it points the wrong way (c), or it goes too far (s). Shrinking repairs only the third.

## 4. More evidence: what a model that searches adds
Let E⁺ contain E and more, and let p⁺ = P(Y = 1 | E⁺). Let q⁺ be a forecast from E⁺ for which (A) holds with E⁺ in place of E, with reading error R⁺ = E[(q⁺ - p⁺)²].

**Proposition 3.** The gain of q⁺ over f is H + V - R⁺, where **V = E[(p⁺ - p)²]** is the value of the extra evidence.

*Proof.* Proposition 1 with E⁺ gives a gain of E[(f - p⁺)²] - R⁺. Write f - p⁺ = (f - p) + (p - p⁺). Given E, the first bracket is fixed, and the second averages to 0 because E[p⁺ | E] = p. So the mixed term vanishes and E[(f - p⁺)²] = H + V. ∎

So a searching model q⁺ leads a model q that only sees E by

**V + (R - R⁺).**

**Evidence explains the part V; reading explains the rest, R - R⁺**, which can have either sign. V ≥ 0: perfect use of more evidence never hurts, but an actual reader is hurt by it when R⁺ > R + V. R - R⁺ is not pure skill either: other evidence can be easier or harder to read. A comparison of the two finished systems shows only the sum.

*Two bodies of evidence, A and B, neither inside the other.* Then L = N + R with N = E[p(1 - p)], and N differs between A and B with either sign. For one reader, the step from A to B mixes N and its own reading error. Comparing two readers on A, and again on B, removes N each time. That is why a test needs all four cells.

*A price in place of the outcome.* Proposition 2 used nothing about Y. The rest of sections 2 to 4 holds for any target T with E[T²] finite, if p is replaced by E[T | E], p(1 - p) by Var(T | E), and (A) is read with T. If T is a market price, "reading error" then means distance from the best guess *of the price*, not of the truth.

## 5. The log score: half of it stays clean
Take ℓ(q, Y) = -Y·ln q - (1 - Y)·ln(1 - q), all forecasts strictly between 0 and 1 and all averages finite. Let KL(p‖q) = p·ln(p/q) + (1 - p)·ln((1 - p)/(1 - q)), with 0·ln 0 = 0.

**Proposition 4.** Under (A), the gain is E[KL(p‖f)] - E[KL(p‖q)]. With more evidence it is E[KL(p‖f)] + E[KL(p⁺‖p)] - E[KL(p⁺‖q⁺)].

*Proof.* Given E and q, Y is 1 with probability p, by (A). So the average loss of q is -p·ln q - (1 - p)·ln(1 - q) = h(p) + KL(p‖q), with h(p) = -p·ln p - (1 - p)·ln(1 - p). The same holds for f. Subtract. For the second line use E⁺, and KL(p⁺‖f) = KL(p⁺‖p) + p⁺·ln(p/f) + (1 - p⁺)·ln((1 - p)/(1 - f)). Given E, p⁺ averages to p, so the last two terms average to KL(p‖f). ∎

**The rule of one half does not survive.** On the log-odds scale, let β be the best multiple of the correction. Take one kind of question only, so f, q and p are constants:

| f | q | p | β | the model |
|---:|---:|---:|---:|---|
| 0.5 | 0.9 | 0.74 | 0.476, below half | gains 0.017 |
| 0.9 | 0.5 | 0.74 | 0.524, above half | loses 0.017 |

(Here β = (logit p - logit f) / (logit q - logit f); the last column is KL(p‖f) - KL(p‖q).) What does stay true: the loss is convex in the multiple λ. So β ≥ 1 means the model is no worse than the formula, and β ≤ 0 means it is no better.

## 6. Our numbers (exploratory, inside the training months)
384 events in 268 groups, February to June 2026; f is our counting rule (Brier 0.205). Each language model was trained on earlier events, with three seeds. 95% intervals from 10,000 draws of whole groups. The question's market price was not shown.

| Forecast | Gain over the counting rule | Size E[g²] | **b, the part deserved** |
|---|---:|---:|---:|
| 1.7B on top of the rule | -0.034 [-0.052, -0.015] | 0.044 | **0.12 [-0.08, 0.32]** |
| the same, one pass | -0.028 [-0.042, -0.014] | 0.024 | **-0.07 [-0.33, 0.20]** |
| the same, lower learning rate | -0.041 [-0.059, -0.022] | 0.043 | **0.02 [-0.15, 0.21]** |
| 4B on top of the rule | -0.061 [-0.085, -0.034] | 0.084 | **0.14 [0.00, 0.29]** |
| 1.7B from nothing | -0.028 [-0.052, -0.001] | 0.080 | **0.33 [0.18, 0.49]** |
| *no language model:* a formula fitted on earlier events | +0.014 [-0.007, +0.036] | 0.047 | **0.65 [0.42, 0.88]** |

- **Every setting, trained once, stays below one half**, over its whole interval. The corrections were large, and between none and a third of them was deserved (point estimates).
- **A good part of the loss is chance**, for the first and the fourth row about half. The three seeds disagree with each other. Taking out the variance between seeds (section 2, point 3) leaves, in the order of the table: -0.018 [-0.036, +0.000], -0.020 [-0.033, -0.006], -0.022 [-0.040, -0.004], -0.033 [-0.059, -0.007] and, for the 1.7B from nothing, +0.004 [-0.020, +0.030]. On the point estimate the whole loss of that last one is chance, and its b would be about 0.54; a lasting loss of up to 0.020 is not excluded. "Chance" here is that of training, and three seeds measure it roughly. All intervals redraw questions, not seeds, so they leave part of that chance out.
- **Is there anything left to find?** We do not know. The fitted formula leans that way, but its interval contains 0. It also uses two facts that the models were not shown (how much of the market's life has passed, and how similar the related markets are), so even a clear gain would not show that anything was left in the evidence the models saw. In the test months it beat the counting rule by 0.041 [0.017, 0.064], one of about twenty numbers there, so a hint and not a result.
- **The older factor** in `STUDY_RESULT.json` (0.05 for the first row, 0.11 for the 4B) is β from section 5, not b: it is on the log-odds scale, after a common shift is taken out, for the average of the seeds. The rule of one half does not apply to it.

## 7. What is not proved, and what would prove us wrong
- **Not proved: that a small model can never match a large one.** Size appears in no proposition. A small model with q = p would reach the ceiling. In our own 39 questions a local 30B model with the same tools was not shown to be worse than the frontier model Sonnet: +0.012 KL [-0.014, +0.039] (above 0: the local model was further away), measured against a price. That does not show that they are equal either.
- **Not shown: that a large model would do better on this evidence.** No frontier model has read these 384 questions. Models of 1.7B and 4B do not speak for all small models.
- **What data can refute.** The equations are bookkeeping: once a model loses to the formula, its reading error is larger than H, whatever the reason. Two claims of ours go beyond that, and each can fail:
  1. *"Something is left to find in this evidence" (H is well above 0).* It would be refuted in practice if several strong readers got the same evidence and none beat the formula, with intervals narrow enough to rule out a useful gain. Then better evidence comes first.
  2. *"Small models trained this way do not read it well enough to help."* It would be refuted if such a model, on new questions, had b above one half with its whole interval.
- **The rival explanation** for a frontier model's lead is its search, the part V. Give both models the evidence that the frontier model found. If its lead then falls to about 0, with a narrow interval, search was the cause. If the lead stays, with an interval clear of 0, search was not the whole cause. "No clear difference" decides neither.
