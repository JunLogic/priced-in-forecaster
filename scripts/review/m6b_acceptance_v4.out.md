# M6b acceptance · demo-v4-pack.zip

Bundle commit `46c442c` · extracted to `<work>/extracted/demo-v4` (scratch directory)

Cold start through index + status 0.522 s · restart 0.536 s · cached T1 ask 1.2 ms

- PASS index served
- PASS offline, demo, Ollama unreachable · offline=True mode=demo ollama_up=False
- PASS demo snapshot badge · 2026-11-28T09:09:00+00:00
- PASS UI labels: spread primary, 90% band (dev-fitted) separate
- PASS cached ask g01 (T1, as_of) · 1.2 ms, p=0.2846344066977936, spread=[0.2646, 0.3046], band=[0.0986, 0.4706]
- PASS cached ask g02 (T1, as_of) · 0.9 ms, p=0.6881596973569806, spread=[0.6681, 0.7082], band=[0.5021, 0.8742]
- PASS cached ask g04 (T2, as_of) · 0.9 ms, p=0.012453684652504913, spread=[0.0102, 0.0166], band=[0.0, 0.1826]
- PASS cached ask g05 (T2, as_of) · 1.0 ms, p=0.5322487104676898, spread=[0.5075, 0.557], band=[0.3415, 0.723]
- PASS cached ask g07 (T3, as_of) · 0.6 ms, p=0.075, spread=[0.0562, 0.0938], band=[0.0, 0.2598]
- PASS cached ask g08 (T4, as_of) · 0.8 ms, p=0.925, spread=[0.9062, 0.9437], band=[0.7402, 1.0]
- PASS cached ask g09 (T5, as_of) · 0.8 ms, p=0.777, spread=[0.3895, 0.817], band=[0.2235, 0.983]
- PASS cached ask g10 (T5, as_of) · 0.7 ms, p=0.21750000000000003, spread=[0.1775, 0.2892], band=[0.0115, 0.4552]
- PASS cached ask g11 (T6, as_of) · 0.7 ms, p=0.011625, spread=[0.0076, 0.0164], band=[0.0, 0.1824]
- PASS cached ask g12 (T7, as_of) · 0.6 ms, p=None, spread=None, band=None
- PASS cached ask live1 (T3, live) · 0.8 ms, p=0.0935, spread=[0.093, 0.094], band=[0.0, 0.26]
- PASS cached ask live2 (T3, live) · 0.8 ms, p=0.9995, spread=[0.9945, 0.9999], band=[0.8285, 1.0]
- PASS price edit
- PASS exclude
- PASS include
- PASS overround
- PASS model switch
- PASS scenario answer keeps spread inside band
- PASS save scenario
- PASS reconstruct seed 0 and 4 · seed 0 20.1% vs hidden 18.5%; seed 4 11.9% vs hidden 9.1%
- PASS evidence rows · 7 rows
- PASS sync refused · Sync requires an online session
- PASS scenario listed after restart
- PASS scenario loads identically
- PASS recompute after restart

29/29 checks passed.
