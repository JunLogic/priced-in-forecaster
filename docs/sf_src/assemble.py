"""Fill results_body.tex placeholders from out/ and write results_final.tex.
    python docs/sf_src/assemble.py docs/sf_src   (expects out/ inside it)"""
import json
import os
import sys

S = sys.argv[1]
O = os.path.join(S, "out")
b = json.load(open(f"{O}/before.json"))["summary"]
a = json.load(open(f"{O}/after.json"))["summary"]
g = json.load(open(f"{O}/grpo05.json"))["steps"]
real = open(f"{O}/tables_real.tex").read().split("\n\n")
body = open(f"{S}/results_body.tex").read()
body = body.replace(r"\TABLESREALMASKED", real[0] + "\n\n" + real[1]).replace(r"\TABLESREALFR", real[2] + "\n\n" + real[3])
body = body.replace(r"\TABLESYNTH", open(f"{O}/tables_synth.tex").read())
body = body.replace(r"\SMALLBEFORE", f"{b['valid_rate'] * 100:.0f}\\%").replace(r"\SMALLAFTER", f"{a['valid_rate'] * 100:.0f}\\%")
body = body.replace(r"\SMALLREWARD", f"${a['mean_reward']:+.2f}$").replace(r"\GRPOSTD", f"{float(g[0][1]):.2f}--{float(g[-1][1]):.2f}")
open(f"{S}/results_final.tex", "w").write(body)
print("ok")
