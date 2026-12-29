# Superforecaster spec: sources and reproduction

Compile (XeLaTeX, twice) from this folder: `xelatex superforecaster.tex`.
Fonts: Latin Modern, Inter, DejaVu Sans Mono.

Reproduce every number (run from the repository root):

    implied forecaster ingest --db pm.db                                   # ~1 h, real Polymarket history
    python docs/sf_src/run_real_gate.py pm.db docs/sf_src/out              # held-out gate (START/END/SEED env vars)
    python docs/sf_src/run_synthetic.py docs/sf_src/out                    # synthetic checks
    python docs/sf_src/make_results_tex.py docs/sf_src/out                 # tables
    python docs/sf_src/make_fig_gate.py docs/sf_src/out                    # figure
    python docs/sf_src/assemble.py docs/sf_src                             # results_final.tex
    # small-model warm-start check (CPU, ~25 min; needs .[train]):
    python docs/sf_src/eval_valid.py syn.db test.jsonl Qwen/Qwen2.5-0.5B-Instruct - 10 before.json

`out/` holds the JSON behind the published numbers. `out/prefix_survival_fix/` is the first held-out run,
before survival ladders were handled (disclosed in Section 7.1 of the spec).
