# Independent recomputation of RESULTS_v1.1.md

Source: `eval/results/fresh-v1.1-none.json` · 9524 task records · commit `0737252` · padding 0.166

## New events (strict D-22): 798 tasks · 27 events

### Calculator-only

- coverage 621/798 · 77.8% [65.1%, 88.7%]
- KL improvement vs heuristic: all +0.0182 [+0.0057, +0.0331] · answered +0.0123 [+0.0019, +0.0237]
- KL improvement vs nearest: all +0.0575 [+0.0200, +0.1137] · answered +0.0738 [+0.0234, +0.1425]
- hidden price inside displayed range 606/621 · 97.6% [91.7%, 100.0%]
- fallbacks 0 · errors 0 · decisions {'copy': 282, 'ladder': 112, 'no_basis': 177, 'partition': 227}
- published strings checked: 15 · missing from report: 0
- independent bootstrap (MT19937, seed 20261129, 20,000 draws):
  coverage 621/798 · 77.8% [64.6%, 88.2%]
  vs heuristic: all +0.0182 [+0.0056, +0.0334] · answered +0.0123 [+0.0019, +0.0235]
  vs nearest: all +0.0575 [+0.0179, +0.1107] · answered +0.0738 [+0.0237, +0.1432]
  inside range 606/621 · 97.6% [91.6%, 100.0%]

### Calculator+fallback

- coverage 642/798 · 80.5% [67.4%, 91.9%]
- KL improvement vs heuristic: all +0.0183 [+0.0053, +0.0332] · answered +0.0121 [+0.0019, +0.0235]
- KL improvement vs nearest: all +0.0576 [+0.0200, +0.1131] · answered +0.0716 [+0.0232, +0.1363]
- hidden price inside displayed range 620/642 · 96.6% [90.8%, 99.7%]
- fallbacks 21 · errors 0 · decisions {'copy': 303, 'ladder': 112, 'no_basis': 156, 'partition': 227}
- published strings checked: 15 · missing from report: 0
- independent bootstrap (MT19937, seed 20261129, 20,000 draws):
  coverage 642/798 · 80.5% [67.0%, 91.3%]
  vs heuristic: all +0.0183 [+0.0056, +0.0335] · answered +0.0121 [+0.0016, +0.0232]
  vs nearest: all +0.0576 [+0.0178, +0.1109] · answered +0.0716 [+0.0233, +0.1366]
  inside range 620/642 · 96.6% [90.7%, 99.6%]

Headline row found: `| New events (strict D-22) | 798 · 27 | 621/798 · 77.8% | 642/798 · 80.5% | +0.0182 [+0.0057, +0.0331] | +0.0183 [+0.0053, +0.0332] |`

## Continuing events, unseen dates (temporal holdout only): 8726 tasks · 229 events

### Calculator-only

- coverage 4299/8726 · 49.3% [42.6%, 55.4%]
- KL improvement vs heuristic: all -0.0064 [-0.1028, +0.0983] · answered -0.0465 [-0.1011, +0.0046]
- KL improvement vs nearest: all +0.1486 [+0.1001, +0.1991] · answered +0.3017 [+0.2134, +0.4022]
- hidden price inside displayed range 3758/4299 · 87.4% [81.8%, 92.5%]
- fallbacks 0 · errors 0 · decisions {'copy': 531, 'ladder': 2758, 'no_basis': 4427, 'partition': 1010}
- published strings checked: 16 · missing from report: 0
- independent bootstrap (MT19937, seed 20261129, 20,000 draws):
  coverage 4299/8726 · 49.3% [42.4%, 56.0%]
  vs heuristic: all -0.0064 [-0.0998, +0.0992] · answered -0.0465 [-0.1039, +0.0029]
  vs nearest: all +0.1486 [+0.0987, +0.2029] · answered +0.3017 [+0.2081, +0.3994]
  inside range 3758/4299 · 87.4% [81.3%, 92.4%]

### Calculator+fallback

- coverage 6921/8726 · 79.3% [73.8%, 84.4%]
- KL improvement vs heuristic: all -0.0517 [-0.1579, +0.0590] · answered -0.0321 [-0.1515, +0.1024]
- KL improvement vs nearest: all +0.1034 [+0.0329, +0.1691] · answered +0.1303 [+0.0463, +0.2167]
- hidden price inside displayed range 5505/6921 · 79.5% [74.2%, 84.2%]
- fallbacks 2622 · errors 0 · decisions {'copy': 2904, 'ladder': 2841, 'no_basis': 1805, 'partition': 1176}
- published strings checked: 16 · missing from report: 0
- independent bootstrap (MT19937, seed 20261129, 20,000 draws):
  coverage 6921/8726 · 79.3% [73.7%, 84.4%]
  vs heuristic: all -0.0517 [-0.1561, +0.0617] · answered -0.0321 [-0.1520, +0.1017]
  vs nearest: all +0.1034 [+0.0334, +0.1724] · answered +0.1303 [+0.0416, +0.2144]
  inside range 5505/6921 · 79.5% [74.1%, 84.4%]

Headline row found: `| Continuing events, unseen dates (temporal holdout only) | 8726 · 229 | 4299/8726 · 49.3% | 6921/8726 · 79.3% | -0.0064 [-0.1028, +0.0983] | -0.0517 [-0.1579, +0.0590] |`

## Verdict

All regenerated cells appear verbatim in the report; JSON point estimates match to 1e-12.
