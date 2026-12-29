"""Turn result JSON files into LaTeX tables for the superforecaster spec.

    python docs/sf_src/make_results_tex.py docs/sf_src/out
Writes out/tables_real.tex, out/tables_synth.tex, out/table_small.tex.
"""

import json
import os
import sys

out = sys.argv[1]


def f(x, digits=3):
    if not x:
        return "--"
    m, lo, hi = x[:3]
    star = r"$^{\ast}$" if (lo > 0 or hi < 0) else ""
    return rf"\vcell{{${m:+.{digits}f}${star}}}{{$[{lo:+.{digits}f},{hi:+.{digits}f}]$}}"


ORDER = ["ladder", "siblings", "isolated", "hidden-event", "all"]


def gate_table(R, mode, caption, label, digits=3):
    H, Rn = R["heuristic"]["raw"], R["random"]["raw"]
    nrand = R["random"]["n"]
    cols = [("heuristic", "single"), ("random", "ensemble")]
    if mode != "masked":
        cols.append(("random", "validated"))
    cols += [("random", "oracle"), ("random", "headroom")]
    head = {"single": "heuristic", "ensemble": f"ensemble$_{{{nrand}}}$", "validated": "validated",
            "oracle": f"oracle$_{{{nrand}}}$", "headroom": "headroom"}
    small = len(cols) >= 5
    lines = [r"\begin{table}[H]", r"\centering" + (r"\scriptsize" if small else r"\footnotesize"),
             r"\setlength{\tabcolsep}{%.1fpt}" % (1.4 if small else 3.5),
             r"\begin{tabular}{@{}l r r " + " ".join("l" for _ in cols) + r"@{}}", r"\toprule",
             ("stratum & $n$ & base & " if small else "stratum & $n$ & base KL & ") + " & ".join(head[c] for _, c in cols) + r"\\", r"\midrule"]
    for s in ORDER:
        g = f"{mode}/{s}"
        if g not in H:
            continue
        row = [s.replace("-", "\\mbox{-}"), str(H[g]["n"]), f"{H[g]['mean_base_kl']:.3f}"]
        for pol, c in cols:
            src = H if pol == "heuristic" else Rn
            row.append(f(src[g].get(c), digits))
        if s == "all":
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def write(name, text):
    with open(os.path.join(out, name), "w") as fh:
        fh.write(text + "\n")


cap_note = (r"KL improvement over the baseline (positive is better), mean and 95\% bootstrap CI over tasks; "
            r"$^{\ast}$ CI excludes zero. Headroom = oracle $-$ null oracle.")
if os.path.exists(os.path.join(out, "real_gate.json")):
    G = json.load(open(os.path.join(out, "real_gate.json")))
    R = G["results"]["non-sports"]
    t = [gate_table(R, "masked", "Real Polymarket, non-sports, masked mode (baseline: nearest market by text). " + cap_note, "tab:real-masked"),
         gate_table(R, "forecast", "Real Polymarket, non-sports, forecast mode, 7 days ahead (baseline: no change). " + cap_note, "tab:real-forecast", 4),
         gate_table(R, "resolve", "Real Polymarket, non-sports, resolve mode (baseline: the market price). " + cap_note, "tab:real-resolve")]
    A = R.get("vs_base_rate", {})
    if A:
        lines = [r"\begin{table}[H]", r"\centering\footnotesize", r"\begin{tabular}{@{}l r r l l l@{}}", r"\toprule",
                 r"stratum & $n$ & base-rate KL & nearest market & heuristic & ensemble$_{%d}$\\" % R["random"]["n"], r"\midrule"]
        for s_ in ORDER:
            if s_ in A:
                a = A[s_]
                if s_ == "all":
                    lines.append(r"\midrule")
                lines.append(" & ".join([s_.replace("-", "\\mbox{-}"), str(a["n"]), f"{a['base_rate_kl']:.3f}",
                                         f(a["nearest"]), f(a["heuristic"]), f(a["ensemble"])]) + r"\\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Masked mode against a second, stronger baseline: the median price of the related markets the policy can see. "
                  r"KL improvement over that baseline, mean and 95\% bootstrap CI over tasks; $^{\ast}$ CI excludes zero.}",
                  r"\label{tab:real-baserate}", r"\end{table}"]
        t.insert(1, "\n".join(lines))
    S = G["results"].get("sports")
    if S:
        t.append(gate_table(S, "masked", "Real Polymarket, sports, masked mode. " + cap_note, "tab:sports-masked"))
    write("tables_real.tex", "\n\n".join(t))
if os.path.exists(os.path.join(out, "synthetic.json")):
    Y = json.load(open(os.path.join(out, "synthetic.json")))
    R = {"heuristic": {"raw": Y["bestofn"]["heuristic"], "n": 1}, "random": {"raw": Y["bestofn"]["random"], "n": 16}}
    write("tables_synth.tex", gate_table(R, "masked", "Synthetic universe (known dynamics), masked mode. " + cap_note, "tab:synth-masked"))
print("ok")
