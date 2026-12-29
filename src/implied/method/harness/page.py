"""``demo-page`` and ``demo-index``: self-contained HTML reports (no external loads) of harness records.

The page shows the question, p0 (source, n), the market-inputs panel, the news/web evidence table, a waterfall from p0
to q, q against the target's own market price (at the END, as a comparison) and the L1 badges. Every log_lr and p0 has
a slider and every item a switch; q recomputes live with ``ARITH_JS``, a line-by-line copy of
``arithmetic.forecast_arithmetic`` (clip 1e-6, logit = ln c - ln(1 - c), stable expit, the sum in list order).
``tests/method/test_harness.py`` runs ARITH_JS under node on fixtures and compares it with Python.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["ARITH_JS", "render_page", "render_index", "write_open_script"]

ARITH_JS = r"""
const P_CLIP = 1e-6;
function clip(p) { return Math.min(Math.max(Number(p), P_CLIP), 1.0 - P_CLIP); }
function logit(p) { const c = clip(p); return Math.log(c) - Math.log1p(-c); }
function expit(x) { x = Number(x); if (x >= 0) { return 1.0 / (1.0 + Math.exp(-x)); } const z = Math.exp(x); return z / (1.0 + z); }
function forecastArithmetic(prior, logLrs) {
  const lp = logit(prior); let s = 0.0;
  for (const v of logLrs) { s += Number(v); }
  const lq = lp + s; const qRaw = clip(expit(lq));
  return {prior: Number(prior), logit_prior: lp, sum_log_lr: s, logit_q_raw: lq, q_raw: qRaw, q: qRaw};
}
"""

CSS = """
body{font:15px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
main{max-width:1060px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:26px 0 8px}
.banner{background:#fff4d6;border:1px solid #e8c766;padding:8px 12px;border-radius:6px;margin-bottom:14px;font-size:14px}
.card{background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:14px 16px;margin:10px 0}
.muted{color:#5b6475;font-size:13px} .big{font-size:34px;font-weight:650}
table{border-collapse:collapse;width:100%;font-size:13.5px} th,td{border-bottom:1px solid #e6e9ef;padding:6px 6px;text-align:left;vertical-align:top}
th{background:#f0f2f6;font-weight:600} td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;margin:2px;border:1px solid}
.ok{background:#e7f6ec;border-color:#9fd3b0;color:#1d6b38} .bad{background:#fdeaea;border-color:#eaa;color:#9b1c1c}
.warn{background:#fff6e0;border-color:#e8c766;color:#7a5a00}
input[type=range]{width:150px;vertical-align:middle} .row{display:flex;gap:28px;flex-wrap:wrap;align-items:flex-end}
.off{opacity:.45} a{color:#1f5fbf} code{background:#f0f2f6;padding:1px 4px;border-radius:3px}
svg text{font:11px system-ui,Segoe UI,Arial,sans-serif}
"""

PAGE_JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const st = {p0: D.p0, items: D.items.map(x => ({on: x.enabled, lr: x.log_lr}))};
function fmt(x, n) { return (x === null || x === undefined) ? '—' : Number(x).toFixed(n === undefined ? 3 : n); }
function recompute() {
  const lrs = []; st.items.forEach(s => { if (s.on) lrs.push(s.lr); });
  const r = forecastArithmetic(st.p0, lrs);
  document.getElementById('q').textContent = fmt(r.q);
  document.getElementById('p0v').textContent = fmt(st.p0, 4);
  document.getElementById('qcmp').textContent = fmt(r.q);
  D.items.forEach((x, i) => {
    document.getElementById('lr' + i).textContent = fmt(st.items[i].lr, 3);
    document.getElementById('row' + i).classList.toggle('off', !st.items[i].on);
  });
  const edited = Math.abs(r.q - D.q) > 1e-9;
  document.getElementById('edited').style.display = edited ? 'inline' : 'none';
  waterfall(r);
}
function waterfall(r) {
  const steps = [{label: 'p0', p: st.p0}]; let lp = logit(st.p0);
  D.items.forEach((x, i) => { if (st.items[i].on && st.items[i].lr !== 0) { lp += st.items[i].lr; steps.push({label: x.id, p: clip(expit(lp))}); } });
  const W = 900, H = 210, pad = 36, bw = Math.max(8, Math.min(46, (W - 2 * pad) / Math.max(1, steps.length) - 8));
  const y = p => H - 24 - p * (H - 44);
  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" role="img" aria-label="waterfall from p0 to q">';
  [0, 0.25, 0.5, 0.75, 1].forEach(g => { s += '<line x1="' + pad + '" x2="' + (W - 8) + '" y1="' + y(g) + '" y2="' + y(g) + '" stroke="#e6e9ef"/><text x="4" y="' + (y(g) + 4) + '" fill="#5b6475">' + g.toFixed(2) + '</text>'; });
  let prev = null;
  steps.forEach((t, i) => {
    const x = pad + 6 + i * (bw + 8);
    if (prev === null) { s += '<rect x="' + x + '" y="' + y(t.p) + '" width="' + bw + '" height="' + (y(0) - y(t.p)) + '" fill="#8a94a6"/>'; }
    else { const a = Math.min(prev, t.p), b = Math.max(prev, t.p); s += '<rect x="' + x + '" y="' + y(b) + '" width="' + bw + '" height="' + Math.max(1, y(a) - y(b)) + '" fill="' + (t.p >= prev ? '#2e8b57' : '#c0392b') + '"/>'; }
    s += '<text x="' + (x + bw / 2) + '" y="' + (H - 8) + '" text-anchor="middle" fill="#1d2330">' + t.label + '</text>';
    prev = t.p;
  });
  const xq = pad + 6 + steps.length * (bw + 8);
  s += '<rect x="' + xq + '" y="' + y(r.q) + '" width="' + bw + '" height="' + (y(0) - y(r.q)) + '" fill="#1f5fbf"/><text x="' + (xq + bw / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-weight="bold">q</text>';
  if (D.target_price !== null) { s += '<line x1="' + pad + '" x2="' + (W - 8) + '" y1="' + y(D.target_price) + '" y2="' + y(D.target_price) + '" stroke="#e67e22" stroke-dasharray="5 4"/><text x="' + (W - 10) + '" y="' + (y(D.target_price) - 4) + '" text-anchor="end" fill="#b35900">market price (shown last)</text>'; }
  s += '</svg>';
  document.getElementById('wf').innerHTML = s;
}
document.getElementById('p0s').addEventListener('input', e => { st.p0 = Number(e.target.value); recompute(); });
D.items.forEach((x, i) => {
  document.getElementById('on' + i).addEventListener('change', e => { st.items[i].on = e.target.checked; recompute(); });
  document.getElementById('sl' + i).addEventListener('input', e => { st.items[i].lr = Number(e.target.value); recompute(); });
});
document.getElementById('reset').addEventListener('click', () => { location.reload(); });
recompute();
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _badges(checks: dict, warnings: Sequence, harness: dict) -> str:
    out = []
    for k, v in (checks or {}).items():
        out.append(f'<span class="badge {"ok" if v.get("ok") else "bad"}" title="{_e(v.get("detail"))}">{_e(k)}</span>')
    for k, v in (harness or {}).items():
        out.append(f'<span class="badge {"ok" if v.get("ok") else "bad"}" title="{_e(v.get("detail"))}">harness:{_e(k)}</span>')
    for w in warnings or []:
        name = w[0] if isinstance(w, (list, tuple)) else str(w)
        det = w[1] if isinstance(w, (list, tuple)) and len(w) > 1 else ""
        out.append(f'<span class="badge warn" title="{_e(det)}">warning: {_e(name)}</span>')
    return " ".join(out)


def _when(s: Optional[str]) -> str:
    return f"{s[:10]} {s[11:16]} UTC" if s and len(s) >= 16 else str(s)


def snapshot_line(record: dict, pack: dict) -> str:
    """The date of the prices (and of the news index, if one was searched), in every report."""
    s, n = pack.get("snapshot") or {}, pack.get("news") or {}
    out = f"Prices from the snapshot of {_when(s.get('as_of') or record['as_of'])}"
    if s.get("age_hours") is not None:
        out += f", {s['age_hours']:.0f} h old when this forecast was made"
    if n.get("source") == "gkg" and n.get("covered_until"):
        out += f"; news index to {_when(n['covered_until'])}"
        if n.get("search_rule"):
            out += f" ({n['search_rule']})"
    return out + "."


def render_page(record: dict, result: Optional[dict] = None, pack: Optional[dict] = None,
                label: str = "LIVE DEMO: not a scored result") -> str:
    result = result or {}
    pack = pack or {}
    q = record["question"]
    br = record["base_rate"]
    tgt = (result.get("target") or pack.get("_target") or {})
    tprice = tgt.get("price") if tgt else None
    mk = {x["id"]: x for x in (pack.get("market") or {}).get("items", [])}
    items = []
    for e in record["evidence"]:
        kind = mk[e["id"]]["kind"] if e["id"] in mk else ("web" if e["id"].startswith("w") else "news")
        items.append({"id": e["id"], "kind": kind, "claim": e["claim"], "url": e["source_url"],
                      "published_at": e.get("published_at"), "log_lr": e["log_lr"], "enabled": bool(e["enabled"]),
                      "reason": e.get("reason") or "", "default_log_lr": mk[e["id"]]["default_log_lr"] if e["id"] in mk else None,
                      "implied_p": mk[e["id"]].get("implied_p") if e["id"] in mk else None,
                      "weight": mk[e["id"]].get("weight") if e["id"] in mk else None,
                      "price": (mk[e["id"]].get("detail") or {}).get("price") if e["id"] in mk else None})
    data = {"p0": br["p0"], "q": record["q"], "items": items, "target_price": tprice}

    def row(i, x):
        sl = (f'<input type="range" id="sl{i}" min="-3" max="3" step="0.01" value="{x["log_lr"]}" aria-label="log_lr of {x["id"]}">'
              f' <span id="lr{i}" class="num"></span>')
        on = f'<input type="checkbox" id="on{i}" {"checked" if x["enabled"] else ""} aria-label="use {x["id"]}">'
        return i, sl, on

    mrows, nrows = [], []
    for i, x in enumerate(items):
        _, sl, on = row(i, x)
        if x["kind"].startswith("market"):
            mrows.append(f'<tr id="row{i}"><td>{on}</td><td><b>{_e(x["id"])}</b><br><span class="muted">{_e(x["kind"])}</span></td>'
                         f'<td>{_e(x["claim"])}<br><span class="muted">{_e(x["reason"])}</span></td>'
                         f'<td class="num">{"—" if x["implied_p"] is None else format(x["implied_p"], ".3f")}</td>'
                         f'<td class="num">{"—" if x["weight"] is None else format(x["weight"], ".2f")}</td>'
                         f'<td class="num">{"—" if x["default_log_lr"] is None else format(x["default_log_lr"], ".3f")}</td>'
                         f'<td>{sl}</td></tr>')
        else:
            nrows.append(f'<tr id="row{i}"><td>{on}</td><td><b>{_e(x["id"])}</b></td>'
                         f'<td><a href="{_e(x["url"])}" rel="noopener noreferrer" target="_blank">{_e(x["claim"])}</a>'
                         f'<br><span class="muted">{_e(x["reason"])}</span></td><td>{_e((x["published_at"] or "")[:16])}</td>'
                         f'<td>{sl}</td></tr>')
    l1 = result.get("l1") or {}
    meta = result.get("meta") or {}
    valid = result.get("valid")
    bounds = result.get("bounds") or []
    bnd = "".join(f'<span class="badge {"ok" if b["ok"] else "warn"}">{_e(b["item"])}: market bound '
                  f'{b["lo"]:.3f}-{b["hi"]:.3f}</span>' for b in bounds)
    cmp = ""
    if tprice is not None:
        cmp = (f'<div class="card"><h2 style="margin-top:0">Comparison (shown last): the market\'s own price</h2>'
               f'<div class="row"><div><div class="muted">Forecast q</div><div class="big" id="qcmp"></div></div>'
               f'<div><div class="muted">Market price of this question at as_of ({_e(tgt.get("ticker"))})</div>'
               f'<div class="big">{tprice:.3f}</div></div></div>'
               f'<p class="muted">The forecast never saw this price (it was denied with its twins). It is a comparison, '
               f'not the truth: the question has not resolved.</p></div>')
    else:
        cmp = '<span id="qcmp" style="display:none"></span>'
    data_json = json.dumps(data).replace("</", "<\\/")  # not inside the f-string: Python 3.11 refuses a backslash there
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(q["text"][:90])}</title><style>{CSS}</style></head><body><main>
<div class="banner">{_e(label)}. Model for the judgement step: <b>{_e(record["log"]["model"])}</b>; as of {_e(record["as_of"])}.
{_e(snapshot_line(record, pack))}
{" Record valid (L1 + harness checks)." if valid else " Record NOT valid: see the badges." if valid is False else ""}</div>
<h1>{_e(q["text"])}</h1>
<p class="muted"><b>Resolves YES if:</b> {_e(q["resolution_criteria"])}<br><b>Deadline:</b> {_e(q["deadline"])}
{" &middot; <b>Market:</b> " + _e(q.get("market_ticker")) if q.get("market_ticker") else ""}</p>
<div class="card"><div class="row">
<div><div class="muted">Forecast q <span id="edited" class="badge warn" style="display:none">edited</span></div><div class="big" id="q"></div></div>
<div><div class="muted">Prior p0 (base rate) = <b id="p0v"></b></div>
<input type="range" id="p0s" min="0.01" max="0.99" step="0.0001" value="{br["p0"]}" aria-label="prior p0"></div>
<div><button id="reset">Reset</button></div></div>
<p class="muted">p0 source: {_e(br.get("reference_class"))} (n = {_e(br.get("n"))}; {_e(br.get("source"))}).</p>
<div id="wf"></div><p class="muted">Waterfall: each enabled item moves the log-odds; green up, red down; blue = q.
Sliders and switches recompute q live with the method's arithmetic.</p></div>
<h2>Market inputs ({len(mrows)})</h2>
<div class="card"><table><thead><tr><th>use</th><th>id</th><th>what the related markets say</th><th>implied</th>
<th>liquidity w</th><th>code default log_lr</th><th>log_lr</th></tr></thead><tbody>{"".join(mrows) or '<tr><td colspan=7>none</td></tr>'}</tbody></table>
<p>{bnd}</p></div>
<h2>News and web evidence ({len(nrows)})</h2>
<div class="card"><table><thead><tr><th>use</th><th>id</th><th>headline / claim</th><th>published</th><th>log_lr</th></tr></thead>
<tbody>{"".join(nrows) or '<tr><td colspan=5>none</td></tr>'}</tbody></table></div>
{cmp}
<h2>Checks</h2><div class="card">{_badges(l1.get("checks"), l1.get("warnings"), result.get("harness"))}
<p class="muted">{_e(record.get("notes"))}</p>
<p class="muted">Wall time {_e(meta.get("wall_s"))} s &middot; record {_e(record["record_id"])}</p></div>
</main><script type="application/json" id="data">{data_json}</script>
<script>{ARITH_JS}{PAGE_JS}</script></body></html>"""


def render_index(rows: Sequence[dict], bench_md_table: Optional[str] = None, local_rows: Sequence[dict] = (),
                 title: str = "Forecast skill: live demo", links: Sequence[tuple] = ()) -> str:
    def tr(r):
        mp = "—" if r.get("market_price") is None else f'{r["market_price"]:.3f}'
        return (f'<tr><td><a href="{_e(r["href"])}">{_e(r["question"])}</a></td><td>{_e(r.get("model"))}</td>'
                f'<td class="num">{r["q"]:.3f}</td><td class="num">{mp}</td><td class="num">{r["n_market_used"]}</td>'
                f'<td><span class="badge {"ok" if r["valid"] else "bad"}">{"pass" if r["valid"] else "fail"}</span></td>'
                f'<td class="num">{r["wall_s"]}</td></tr>')
    head = ('<tr><th>question</th><th>Step E model</th><th>q</th><th>market price (shown last)</th>'
            '<th>market inputs used</th><th>L1</th><th>wall s</th></tr>')
    more = "".join(f'<li><a href="{_e(h)}">{_e(t)}</a></li>' for h, t in links)
    more = f"<ul>{more}</ul>" if more else ""
    bench = ""
    if bench_md_table:
        bench = f'<h2>Benchmark (SMOKE)</h2><div class="card"><pre style="white-space:pre-wrap">{_e(bench_md_table)}</pre></div>'
    local = ""
    if local_rows:
        local = (f'<h2>Local model vs Claude, same questions</h2><div class="card"><table><thead>{head}</thead><tbody>'
                 f'{"".join(tr(r) for r in local_rows)}</tbody></table></div>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title><style>{CSS}</style></head><body><main>
<div class="banner">LIVE DEMO: these are forecasts, not scored results. Most have not resolved yet. The market price
column is shown only as a comparison; the forecast never saw it.</div>
<h1>{_e(title)}</h1>
<p class="muted">Each forecast: code finds the base rate, related prediction-market prices and news; the model only judges
which evidence counts and how much; code computes q. Click a question for its interactive report.</p>
{more}
<div class="card"><table><thead>{head}</thead><tbody>{"".join(tr(r) for r in rows)}</tbody></table></div>
{local}{bench}
</main></body></html>"""


def write_open_script(path) -> None:
    Path(path).write_text("# Opens the forecast demo in your default browser.\n"
                          "Start-Process (Join-Path $PSScriptRoot 'index.html')\n", encoding="utf-8")
