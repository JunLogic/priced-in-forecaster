# Specification source

Compile with XeLaTeX (twice), from this folder:

    xelatex implied_spec.tex && xelatex implied_spec.tex

Fonts: Latin Modern Roman + Latin Modern Math, Inter (headings), DejaVu Sans Mono.
Swap them in the preamble if unavailable.

Figures are regenerated from the package (run from the repository root):

    python docs/spec_src/make_figs.py docs/spec_src      # Figure 2 (worked-example distributions)
    python docs/spec_src/make_e1_fig.py docs/spec_src    # Figure 3 + e1_results.json (synthetic E1)

`status.tex` holds the implementation-status tags and `results.tex` the validation section;
update both when the code changes.
