# Priced In, on one page

**Draft, 25 December 2026. An experimental student project. Nobody named in its forecasts has endorsed them.**

**The problem.** Prediction markets put a number on many questions, but not on many that matter for policy. Analysts fill the gap with a judgement that is hard to inspect.

**What we built.** You ask a yes or no question with a deadline. The tool counts how similar cases ended, looks at related markets and dated news, and lets an AI judge how much each piece should count. Ordinary code does the sums.
The page then shows every step. If you disagree, you change that step and see your own number.

**An example.** *Will Australia formally move to end Landbridge's lease of Darwin Port by the end of 2027?* We say 10%. We started at 15%, because few past questions on world politics ended in Yes. The company refuses to sell and has taken Australia to
an international tribunal, which lowers it. The prime minister has repeated his promise, which raises it again. He was also reported as saying that the legal case should run first; our forecast has no step for that, so the number may be too high. The page says what would change our mind.

**What we know about its quality.**
- We have never shown it to be better than a market. Where a price exists, use the price.
- Information from related markets seems to help it, in small tests.
- We trained small AI models ourselves. In a final test on 460 later questions, looked at once, we could not show that training had made our model better (a small gain could have been missed). Always saying "28%" scored a little better than it did, a gap that can be luck.
- The version that explains itself was about as far from the market price as the older one on 32 questions (a small test: it could still be somewhat worse, or a little better). A second test on 37 other questions said the same; both together, 69 questions: 0.011 nearer to the price, 95% interval from 0.045 nearer to 0.025 further away. With the small free model it was further away than the older one.
- No forecast on the Asia-Pacific has been settled yet, so there is no track record there.

**How to use it.** As a structured way to disagree: where do we differ, and what evidence would settle it? Not as a basis for decisions.

**Where to look.** Open `DEMO\START.html` (on the author's computer; these pages are not in the repository). The full account, with every failure and its numbers, is linked at the top of this page.
