"""Builds DEMO\\BEFORE_AFTER.html from the stored records of the five demo forecasts (outside git) and ``before_after_text.json``.

    python scripts/method/before_after.py [DEMO folder]

Numbers come from the files; the comments are written by hand and were read against them. Run it again after a rerun, and read the comments again too.
"""
import html, json, sys  # noqa: E401
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from implied.method.harness import explain as X  # noqa: E402
from implied.method.harness.report import _move  # noqa: E402
D = Path(sys.argv[1] if len(sys.argv) > 1 else r"E:\priced-in-pc\DEMO"); N = D / "forecasts_v04"; OLD = D / "forecasts"; PRE = N / "_earlier_runs"
e = lambda s: html.escape(str(s), quote=True)
def load(d):
    r, s, p, j = (json.loads((d / f"{n}.json").read_text(encoding="utf-8")) for n in ("record", "result", "pack", "judgement"))
    return X.build_view(r, s, p, judgement=j), s
pct = X.pct_text
def q_of(d): return json.loads((d / "result.json").read_text(encoding="utf-8"))["q"]

TXT = json.loads(Path(__file__).with_name("before_after_text.json").read_text(encoding="utf-8"))

def steps(v, names=None, starts=None):
    """The start and every step as rows: number, what, move."""
    out = []
    many = len(v["parts"]) > 1
    for i, p in enumerate(v["parts"]):
        if many:
            out.append(f'<li class="part"><b>{e(p["name"])}</b></li>')
        out.append(f'<li><span class="n">{pct(p["start"]["p"])}</span><span>{e((starts or {}).get(str(i)) or "Starting point")}</span></li>')
        for s in p["steps"]:
            a, b = s["link"]
            t = _move(a, b)
            out.append(f'<li><span class="mv">{arrow(a, b)}</span><span>{e((names or {}).get(s["id"]) or s["name"])}</span></li>')
        if many:
            out.append(f'<li class="sum"><span class="n">{pct(p["p"])}</span><span>chance of this part</span></li>')
    if many:
        out.append(f'<li class="sum all"><span class="n">{pct(v["q"])}</span><span>{" × ".join(pct(p["p"]) for p in v["parts"])}: all parts must happen</span></li>')
    else:
        out.append(f'<li class="sum all"><span class="n">{pct(v["q"])}</span><span>forecast</span></li>')
    return "<ol>" + "".join(out) + "</ol>"

def arrow(a, b):
    k = round(100 * b) - round(100 * a)
    return f'<span aria-hidden="true">{"▲" if k > 0 else "▼" if k < 0 else "–"}</span> {"up" if k > 0 else "down" if k < 0 else "about"} {abs(k)}' if k else "no change"

def old_view(name):
    d = OLD / name; r, s, p, j = (json.loads((d / f"{n}.json").read_text(encoding="utf-8")) for n in ("record", "result", "pack", "judgement"))
    return X.build_view(r, s, p, judgement=j, story=json.loads((D / "previews" / name / "story.json").read_text(encoding="utf-8")))

def pair(name):
    t = TXT[name]
    vo = old_view(name); vn, _ = load(N / name)
    col = lambda cls, head, sub, v, names, starts, href, said: (f'<section class="{cls}"><p class="when">{head}</p><p class="big">{pct(v["q"])}</p><p class="say">{said}</p>'
        f'<h4>How it got there</h4>{steps(v, names, starts)}<p class="go"><a href="{href}">{sub}</a></p></section>')
    return (f'<article id="{name}"><h2>{e(t["title"])}</h2><p class="q">{e(vn["question"]["text"])}</p><div class="pair">'
            + col("old", "Before: 22 December", "Open the old page", vo, t["old_names"], t["old_starts"], f"forecasts/{name}/report.html", t["old_say"])
            + col("new", "After: 23 December", "Open the new page", vn, t.get("new_names"), t["new_starts"], f"forecasts_v04/{name}/report.html", t["new_say"])
            + f'</div><div class="why"><h3>What changed, and why</h3>{"".join(f"<p>{x}</p>" for x in t["why"])}</div></article>')

ROWS = [("albanese-next-pm", "Albanese stays Prime Minister"), ("darwin-port", "A formal step to end the Darwin Port lease"), ("li-qiang-standing-committee", "Li Qiang stays in China’s top leadership"),
        ("aukus-first-submarine-rotation", "First AUKUS submarine arrives by the end of 2027"), ("china-trade-measure-australia", "China takes a new trade measure against Australia")]
def strip():
    out = []
    for name, title in ROWS:
        s = json.loads((N / name / "result.json").read_text(encoding="utf-8"))
        votes = sorted(v["q"] for v in s["meta"]["votes"] if v["valid"]); q = s["q"]
        single = [q_of(d) for d in sorted(PRE.glob(name + "-run*"))]
        old = [q_of(OLD / name)] if (OLD / name).exists() else []
        dots = "".join(f'<i class="s" style="left:{100 * x:.1f}%"></i>' for x in single) + "".join(f'<i class="o" style="left:{100 * x:.1f}%"></i>' for x in old)
        dots += f'<i class="r" style="left:{100 * votes[0]:.1f}%;width:{100 * (votes[-1] - votes[0]):.1f}%"></i>' + "".join(f'<i class="{"m" if x == q else "v"}" style="left:{100 * x:.1f}%"></i>' for x in votes)
        words = (f"Old version: {pct(old[0])}. " if old else "") + f"Single runs today: {', '.join(map(pct, single))}. Asked three times: {', '.join(map(pct, votes))}."
        out.append(f'<li><p class="t">{e(title)}</p><div class="line" aria-hidden="true">{dots}</div><p class="w">{words}</p></li>')
    return '<ul class="strip">' + "".join(out) + '</ul><p class="ends" aria-hidden="true"><span>0% never</span><span>50%</span><span>100% certain</span></p>'

SAW = " A web search showed it betting odds on this question."
def cards():
    out = []
    for name in ("li-qiang-standing-committee", "aukus-first-submarine-rotation", "china-trade-measure-australia"):
        v, res = load(N / name); lo, hi = min(v["range"]["votes"]), max(v["range"]["votes"])
        out.append(f'<li><a href="forecasts_v04/{name}/report.html"><span class="big">{pct(v["q"])}</span><span class="qq">{e(v["question"]["text"])}</span>'
                   f'<span class="sp">Asked three times: {", ".join(pct(x) for x in sorted(v["range"]["votes"]))}.{" Not stable: read it as a range." if hi - lo > .15 else ""}{SAW if res.get("price_seen") else ""}</span></a></li>')
    return '<ul class="cards">' + "".join(out) + "</ul>"

CSS = """
:root{--bg:#fff;--ink:#16181b;--dim:#5a6068;--rule:#cfd3d8;--band:#7f9bb8;--accent:#1f5c99;--tint:#f3f5f7;--display:"Iowan Old Style","Sitka Banner","Sitka Text","Palatino Linotype",Palatino,Georgia,serif;--text:Charter,"Bitstream Charter","Sitka Text",Cambria,Georgia,serif;--ui:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif}
@media (prefers-color-scheme:dark){:root{--bg:#131519;--ink:#e9e7e2;--dim:#a2a7ae;--rule:#3a3f46;--band:#5f7f9f;--accent:#8fbbe8;--tint:#1b1e23}}
*,*::before,*::after{box-sizing:border-box} html{-webkit-text-size-adjust:100%} body{margin:0;background:var(--bg);color:var(--ink);font:19px/1.55 var(--text);font-variant-numeric:lining-nums;overflow-wrap:break-word}
main{max-width:1080px;margin:0 auto;padding:40px 40px 90px} h1,h2,h3,h4,p,ul,ol,dl,dd{margin:0;padding:0} ul,ol{list-style:none} h1,h2,h3{text-wrap:balance} p{text-wrap:pretty}
a{color:inherit;text-underline-offset:.18em;text-decoration-thickness:1px} a:hover{text-decoration-thickness:2px} a:focus-visible{outline:3px solid var(--accent);outline-offset:3px}
.kick{font:600 14px/1.4 var(--ui);color:var(--dim)} header{border-top:6px solid;padding-top:14px} h1{font:600 clamp(34px,5.2vw,60px)/1.06 var(--display);letter-spacing:-.014em;margin:.35em 0 .4em;max-width:16em}
.lede{font-size:1.14em;max-width:36em} .lede+.lede{margin-top:.7em} .warn{margin-top:1.6em;border-left:5px solid var(--accent);padding:.1em 0 .1em 1em;max-width:38em} .warn b{font-weight:700}
article,.sec{margin-top:74px;border-top:3px solid;padding-top:14px} h2{font:600 clamp(26px,3.4vw,38px)/1.15 var(--display);letter-spacing:-.008em} .q{color:var(--dim);margin-top:.5em;max-width:40em}
h3{font:600 23px/1.25 var(--display)} h4{font:600 14px/1.4 var(--ui);color:var(--dim);margin:1.3em 0 .3em}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:0 44px;margin-top:26px} .pair section{border-top:1px solid var(--rule);padding-top:12px} .pair .new{border-top:5px solid var(--accent);padding-top:8px}
.when{font:600 15px/1.4 var(--ui);color:var(--dim)} .new .when{color:var(--ink)} .big{font:600 76px/1.05 var(--display)} .old .big{color:var(--dim)} .say{min-height:4.7em}
ol li{display:grid;grid-template-columns:5.2em 1fr;gap:0 .9em;padding:.42em 0;border-top:1px solid var(--rule);font-size:.9em;line-height:1.4} ol .n{font:600 1.25em/1.15 var(--display)} .mv{font:600 .86em/1.65 var(--ui);white-space:nowrap}
ol .part{display:block;border-top:0;padding-top:1em} ol .part:first-child{padding-top:.2em} ol .sum{border-top:1px solid var(--ink)} ol .all{border-top-width:2px;font-weight:600}
.go{margin-top:1em} .why{margin-top:30px;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2.4fr);gap:0 34px} .why h3{grid-row:1/span 20} .why p{grid-column:2;max-width:38em} .why p+p{margin-top:.7em}
.sec>p{max-width:38em;margin-top:.8em} .strip{margin-top:28px} .strip li{padding:1em 0 .5em;border-top:1px solid var(--rule)} .strip li:first-child{border-top:0} .strip .t{font-weight:600;line-height:1.35} .strip .w{font:15px/1.45 var(--ui);color:var(--dim)}
.line{position:relative;height:36px;margin:8px 9px 0;background:linear-gradient(var(--rule),var(--rule)) 0 50%/100% 1px no-repeat} .line i{position:absolute;top:50%;transform:translate(-50%,-50%);width:14px;height:14px;border-radius:50%}
.line .s,.key .s{border:2px solid var(--dim);background:var(--bg)} .line .o,.key .o{border-radius:0;background:var(--dim);width:12px;height:12px} .line .o{top:2px} .line .v,.key .v{background:var(--band)} .line .m,.key .m{background:var(--ink);width:20px;height:20px} .line .r{height:6px;border-radius:0;transform:translateY(-50%);background:var(--band);opacity:.5}
.ends{display:grid;grid-template-columns:1fr auto 1fr;font:14px/1.4 var(--ui);color:var(--dim);max-width:none!important;margin-top:.2em!important} .ends span:last-child{text-align:right}
.key{display:flex;flex-wrap:wrap;gap:.5em 1.6em;font:15px/1.5 var(--ui);margin-top:18px} .key li{display:flex;align-items:center;gap:.5em} .key i{display:inline-block;width:14px;height:14px;border-radius:50%;flex:none}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:0 34px;margin-top:22px} .cards a{display:block;border-top:5px solid var(--accent);padding:10px 0 20px;text-decoration:none} .cards span{display:block} .cards .big{font-size:56px} .qq{line-height:1.4;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:.18em} .sp{font:15px/1.45 var(--ui);color:var(--dim);margin-top:.6em}
.list{margin-top:18px} .list li{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2.4fr);gap:0 34px;padding:.9em 0;border-top:1px solid var(--rule)} .list li>b{line-height:1.35} .list p{max-width:38em}
@media (max-width:760px){body{font-size:18px} main{padding:22px 18px 60px} .pair,.why,.cards,.list li{grid-template-columns:minmax(0,1fr)} .pair section+section{margin-top:34px} .say{min-height:0} .why p{grid-column:1;margin-top:.6em} .big{font-size:64px} article,.sec{margin-top:54px} .list li>b{margin-bottom:.25em}}
.big,.n,ol .n,h1,h2,h3,.strip .w,.sp{font-variant-numeric:lining-nums}
@media print{article,.sec{break-inside:avoid}}
"""
KEY = ('<ul class="key"><li><i class="o"></i>the old version, one run</li><li><i class="s"></i>earlier single runs of the new version</li>'
       '<li><i class="v"></i>the three runs behind the new page</li><li><i class="m"></i>the middle one, which the page shows</li></ul>')
P = TXT["page"]
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark"><title>Two forecasts, before and after</title><style>{CSS}</style></head><body><main>
<header><p class="kick">Priced In, 23 December 2026</p><h1>{P["h1"]}</h1>{"".join(f'<p class="lede">{x}</p>' for x in P["lede"])}<p class="warn">{P["warn"]}</p></header>
{pair("albanese-next-pm")}{pair("darwin-port")}
<section class="sec" id="again"><h2>{P["again_h"]}</h2>{"".join(f"<p>{x}</p>" for x in P["again"])}{KEY}{strip()}{"".join(f"<p>{x}</p>" for x in P["again_after"])}</section>
<section class="sec" id="new"><h2>{P["new_h"]}</h2><p>{P["new"]}</p>{cards()}</section>
<section class="sec" id="rules"><h2>{P["rules_h"]}</h2><ul class="list">{"".join(f"<li><b>{a}</b><p>{b}</p></li>" for a, b in P["rules"])}</ul></section>
<section class="sec" id="aside"><h2>{P["aside_h"]}</h2><p>{P["aside"]}</p><ul class="list">{"".join(f"<li><b>{a}</b><p>{b}</p></li>" for a, b in P["asides"])}</ul></section>
<section class="sec" id="unknown"><h2>{P["unknown_h"]}</h2>{"".join(f"<p>{x}</p>" for x in P["unknown"])}</section>
</main></body></html>"""
(D / "BEFORE_AFTER.html").write_text(page, encoding="utf-8", newline="\n")
print(len(page))
