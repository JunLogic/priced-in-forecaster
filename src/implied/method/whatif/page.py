"""``what_if.html``: one self-contained page (scenario switches, then the map), in the Broadsheet look of the reports.

Python writes the words and the starting numbers; the page recomputes with ``model.WHATIF_JS`` and draws with ``PAGE_JS``.
"""

from __future__ import annotations

import html
import json

from ..harness.explain import day, pct_text
from ..harness.report_css import BASE, BROADSHEET
from . import model as M

__all__ = ["render"]

CSS = r"""
h1{margin-bottom:14px} .lead{font-size:1.15em;line-height:1.45;max-width:33em} .lead+.notice{margin-top:22px;max-width:44em}
.kinds{display:grid;grid-template-columns:1fr 1fr;gap:10px 40px;margin-bottom:34px;font-size:.92em} .kinds .tag{margin:0 .5em 0 0}
.tag{font-family:var(--ui);color:var(--dim);background:var(--bg)} .tag.sure{border-style:solid;color:var(--ink);border-color:var(--ink)} .tag.guess{border-style:dashed}
/* choose a forecast */
.pick{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));border:solid var(--ink);border-width:1px 0} .pick label{position:relative;cursor:pointer;padding:14px 14px 16px;border-left:1px solid var(--rule);display:block} .pick label:first-of-type{border-left:0}
.pick input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:pointer} .pick .n{font-size:40px;line-height:1;font-weight:600;display:block} .pick .t{font-family:var(--ui);font-size:14.5px;line-height:1.35;display:block;margin-top:9px;text-decoration:underline;text-decoration-color:var(--dim);text-underline-offset:.2em}
.pick label:hover .t{text-decoration-color:currentColor} .pick label:has(input:checked){background:var(--ink);color:var(--bg)} .pick input:checked~.t{text-decoration:none;font-weight:600} .pick label:has(input:focus-visible){outline:3px solid var(--accent);outline-offset:3px;z-index:1}
/* one forecast */
.panel{margin-top:34px} .panel[hidden]{display:none} .panel>h3{font-family:var(--display);font-size:1.6em;line-height:1.2;font-weight:600;max-width:27em} .panel>.why{margin-top:.55em;max-width:40em;font-size:.95em} .panel>.src{margin-top:.6em}
.work{display:grid;grid-template-columns:minmax(0,1fr) 330px;grid-template-areas:"sw score" "tr score";gap:0 56px;margin-top:26px;align-items:start} .sws{grid-area:sw} .result{grid-area:score;position:sticky;top:18px;border-top:3px solid var(--ink);padding-top:12px} .trail{grid-area:tr}
.sws legend,.trail h4,.mapout h3,.sub{font-family:var(--ui);font-size:16px;font-weight:600;margin:0}
.sws li{padding:15px 0;border-top:1px solid var(--rule)} .sws ul{margin-top:10px} .sws .tag{margin:0;white-space:normal}
.sw{display:grid;grid-template-columns:28px 1fr;gap:0 12px;cursor:pointer;align-items:start} .sw input{width:24px;height:24px;margin:2px 0 0;accent-color:var(--accent);cursor:pointer} .sw b{font-size:1.08em;line-height:1.35;font-weight:600}
.under{padding-left:40px} .under>*{margin-top:.4em} .says{font-size:.88em;line-height:1.5} .rule{color:var(--dim)} .msg{font-weight:600;font-size:.9em;border-left:4px double var(--accent);padding-left:.7em} .msg:empty{display:none}
.dial{font-family:var(--ui);font-size:15px;border:1px solid var(--rule);padding:10px 14px 12px;margin-top:.8em!important} .dial[hidden]{display:none} .dial label{display:block} .dial output{font-weight:600} .slide{display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:center;margin-top:4px} input[type=range]{width:100%;height:32px;margin:0;accent-color:var(--accent);cursor:pointer}
.dial button,.links button{margin:6px 0 0;padding:.3em .8em} .dial button[hidden],.links button[hidden]{display:none}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px} .pair .n{display:block;font-size:64px;line-height:1.02;font-weight:600;letter-spacing:-.03em} .pair .t{font-family:var(--ui);font-size:14.5px;line-height:1.3;display:block} .pair .old .n{color:var(--dim);font-weight:400}
.result .ruler{margin-top:12px} .track .was{position:absolute;bottom:0;width:0;height:28px;border-left:3px dotted var(--dim);margin-left:-1px} .mark{transition:left .25s} .line{font-size:.95em;line-height:1.45;margin-top:12px} .check{font-family:var(--ui);font-size:14.5px;line-height:1.45;color:var(--dim);margin-top:10px}
.trail{border-top:3px double var(--ink);padding-top:14px;margin-top:6px} .trail li{display:grid;grid-template-columns:7.4em 1fr;gap:0 14px;padding:12px 0;border-top:1px solid var(--rule)} .trail ol{margin-top:8px} .trail li:first-child{border-top:0} .trail .n{font-size:1.15em;white-space:nowrap;font-weight:600} .trail .n i{font-style:normal;font-weight:400;color:var(--dim)} .trail .d{font-size:.92em;line-height:1.45} .trail .d b{display:block}
.trail details{margin-top:14px} table{border-collapse:collapse;width:100%;font-family:var(--ui);font-size:14.5px;line-height:1.35} th,td{text-align:left;vertical-align:top;padding:7px 10px 7px 0;border-top:1px solid var(--rule)} thead th{border-top:0} tbody th{font-weight:400} .ph th{font-weight:600;border-top:1px solid var(--ink)} .out td,.out th{font-weight:600;border-top:1px solid var(--ink)} .off td:last-child{color:var(--dim)}
/* the map */
.sec>p{max-width:42em} .sec>p+p{margin-top:.7em} .net{display:grid;grid-template-columns:minmax(0,1fr) 46px minmax(0,1fr) 46px minmax(0,1fr) 46px minmax(0,1fr);margin-top:30px;row-gap:34px}
.node{border:2px solid var(--ink);padding:12px 13px 13px;display:flex;flex-direction:column;min-width:0} .node.behind{border-style:dashed;border-width:1.5px} .node.mine{background:var(--ink);color:var(--bg)} .node.mine .dim,.node.mine .tag{color:inherit}
.node{color:var(--ink);font-size:1em} .node .k{font-family:var(--ui);font-size:13px;line-height:1.3;color:var(--dim)} .node.mine .k,.node.mine .was{color:inherit} .node h3{font-family:var(--display);font-weight:600;font-size:1.06em;line-height:1.22;margin:5px 0 4px} .node .now{font-size:46px;font-weight:600;line-height:1.05;margin-top:auto;padding-top:8px;letter-spacing:-.02em} .node .was{font-family:var(--ui);font-size:14px;line-height:1.35;min-height:2.7em;color:var(--dim)}
.tri{display:grid;grid-template-columns:repeat(3,auto);margin-top:8px;border:1px solid currentColor} .tri label{position:relative;font-family:var(--ui);font-size:14px;text-align:center;padding:8px 2px;min-height:38px;cursor:pointer;line-height:1.3} .tri label+label{border-left:1px solid currentColor} .tri input{position:absolute;inset:0;width:100%;height:100%;opacity:0;margin:0;cursor:pointer} .tri label:has(input:checked){background:var(--ink);color:var(--bg);font-weight:600} .node.mine .tri label:has(input:checked){background:var(--bg);color:var(--ink)} .tri label:hover{text-decoration:underline} .tri label:has(input:focus-visible){outline:3px solid var(--accent);outline-offset:2px;z-index:1}
.join{position:relative;display:grid;place-items:center} .join::before{content:"";position:absolute;left:0;right:0;top:50%;height:2px;margin-top:-1px;background:var(--ink)} .join.live::before{height:8px;margin-top:-4px} .join>span,.lk .no{position:relative;width:28px;height:28px;border-radius:50%;border:2px solid var(--ink);background:var(--bg);display:grid;place-items:center;font:600 14px/1 var(--ui)} .gap{min-width:0} .brk{display:none}
.mapout{border:solid var(--ink);border-width:1px 0;margin-top:28px;padding:16px 0 18px;min-height:5.5em} .mapout ul{margin-top:8px} .mapout li{padding:.45em 0;max-width:46em;font-size:.95em;line-height:1.45} .mapout .msg{margin-top:.6em;max-width:44em} .mapout button{margin-top:12px}
.links{margin-top:14px} .lk{display:grid;grid-template-columns:28px minmax(0,1fr) 320px;gap:0 18px;padding:20px 0;border-top:1px solid var(--rule)} .lk h4{font-size:1.08em;line-height:1.3;margin:0 0 .4em} .lk p{font-size:.92em} .lk .tag{display:inline-block;margin:.7em 0 0;white-space:normal} .two2{font-family:var(--ui);font-size:14.5px;line-height:1.35} .two2>div{display:grid;grid-template-columns:62px 1fr;gap:12px;align-items:baseline} .two2 .n{font-size:27px;font-weight:600;line-height:1.25;text-align:right} .two2 .msg{margin-top:.5em} .two2>.dim{margin-top:8px;font-size:14px} .two2>.dim:first-child{margin:0 0 4px} .two2 label{display:block}
.sub{margin-top:38px} .leftout2 li{padding:.6em 0;border-top:1px solid var(--rule);font-size:.92em;max-width:46em} .leftout2{margin-top:10px} .foot p{max-width:64em} .foot p+p{margin-top:.5em}
@media screen and (max-width:900px){.work{display:block} .result{top:0;background:var(--bg);z-index:3;padding-bottom:10px;border-bottom:1px solid var(--ink);margin-bottom:18px} .pair .n{font-size:46px} .result .ruler,.line{margin-top:6px} .line{font-size:.88em}
 .net{grid-template-columns:minmax(0,1fr);row-gap:0;max-width:430px} .join{height:46px} .join::before{left:50%;right:auto;top:0;bottom:0;height:auto!important;width:2px;margin:0 0 0 -1px!important} .join.live::before{width:8px;margin-left:-4px!important} .gap{height:34px;display:block} .node .was{min-height:0} .lk{grid-template-columns:28px minmax(0,1fr)} .two2{grid-column:2;margin-top:14px}
 .pick{grid-template-columns:minmax(0,1fr)} .pick label{display:grid;grid-template-columns:3.6em 1fr;gap:12px;align-items:center;padding:10px 12px;border-left:0;border-top:1px solid var(--rule)} .pick label:first-of-type{border-top:0} .pick .n{font-size:28px} .pick .t{margin:0;font-size:15.5px}}
@media screen and (max-width:720px){.kinds{grid-template-columns:1fr} .under{padding-left:0} .trail li{grid-template-columns:1fr;gap:.2em} .result .ends{display:none} .result .track{height:20px} .result .track .mark,.result .track .was{height:20px}}
@media (prefers-reduced-motion:reduce){.mark{transition:none}}
@media print{.dial button,.mapout button{display:none} .result{position:static}}
"""

PAGE_JS = r"""
const D = JSON.parse(document.getElementById('data').textContent), $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) { e.className = cls; } if (text !== undefined) { e.textContent = text; } return e; };
const pct = p => p <= 0 ? 'No' : p >= 1 ? 'Yes' : p < 0.005 ? 'less than 1%' : p >= 0.995 ? 'more than 99%' : Math.floor(100 * p + 0.5 + 1e-9) + '%';
const big = p => p > 0 && p < 0.005 ? '<1%' : p >= 0.995 && p < 1 ? '>99%' : pct(p);
const q1 = s => '“' + s + '”', cap = s => s[0].toUpperCase() + s.slice(1);
const strength = x => { const a = Math.abs(x); return a < 0.05 ? 'no effect' : (a < 0.25 ? 'slightly ' : a < 0.6 ? 'somewhat ' : 'strongly ') + (x > 0 ? 'Yes' : 'No'); };

/* ---------------------------------------------------------------- part 1 */
const on = {}, dials = {};
function fill(dl, s, c) {
  const v = valueOf(s, c, dl.st), stops = c.op === 'push' ? D.stops : D.chances, k = stops.indexOf(v), text = c.op === 'push' ? D.words[k] : pct(v);
  dl.range.value = k; dl.range.setAttribute('aria-valuetext', text); dl.out.textContent = text; dl.back.hidden = !(s.id in dl.st);
}
function draw(Q) {
  const f = D.forecasts[Q.id], r = applyOn(f, Q.scenarios, on[Q.id], dials[Q.id]), P = $('p-' + Q.id), g = c => P.querySelector('.' + c);
  const by = {}; Q.scenarios.forEach(s => { by[s.id] = s; });
  Q.scenarios.forEach(s => { const d = $('d-' + Q.id + '-' + s.id); if (d) { d.hidden = !on[Q.id].includes(s.id); } });
  const any = on[Q.id].length > 0, many = on[Q.id].length > 1;
  g('new').querySelector('.n').textContent = big(r.q); g('new').querySelector('.t').textContent = any ? (many ? 'If all of this happens' : 'If this happens') : 'Nothing switched on';
  g('mark').style.left = 100 * r.q + '%';
  const a = pct(f.q), b = pct(r.q);
  g('line').textContent = !any ? 'Switch something on to see the number move.' : r.q === 0 ? 'The answer would be No.' : r.q === 1 ? 'The answer would be Yes.' :
    a === b ? 'The number hardly moves.' : (r.q > f.q ? '▲ Up' : '▼ Down') + ' from ' + a + ' to ' + b + '.';
  const top = limitOf(f.q, r.q);
  g('check').textContent = !any || top === null || top > 0.99 ? '' : 'What this says about today: if our ' + a + ' is right, the chance that ' + (many ? 'all of this happens' : 'this happens') + ' is at most ' + pct(top) + '.';
  const ol = g('moves'); ol.replaceChildren();
  const row = (from, to, head, why) => {
    const li = el('li'), n = el('span', 'n'), d = el('div', 'd');
    if (from === null || from === to) { n.append(el('i', '', 'no change')); } else { n.append(el('i', '', pct(from) + ' → '), pct(to)); }
    d.append(el('b', '', head)); if (why) { d.append(why); } li.append(n, d); ol.append(li);
  };
  const names = {}, stepsOf = {}, pname = {}; f.parts.forEach(p => { pname[p.id] = p.name; stepsOf[p.id] = p.steps.length; p.steps.forEach(s => { names[s.id] = s.name; }); });
  r.trail.forEach(t => {
    const s = by[t.scenario];
    if (t.op === 'settle') {
      const c = s.changes[0], n = stepsOf[c.part], one = f.parts.length === 1;
      row(t.from, t.to, (one ? 'The answer is now known: ' : 'One step is now known: ' + q1(pname[c.part]) + ', ') + (c.to ? 'yes' : 'no'),
        (c.to || one ? '' : 'Every step is needed for a Yes. One that fails decides the answer. ') + (n === 1 ? 'The one piece' : 'The ' + n + ' pieces') + ' of evidence about ' + (one ? 'it' : 'this step') + ' no longer count' + (n === 1 ? 's' : '') + ': nothing is left to guess.');
    } else if (t.op === 'keep') { row(t.from, t.to, (r.state.keep[t.step] === 0 ? 'Taken out: ' : 'Now counts half: ') + q1(names[t.step]), t.why); }
    else if (t.op === 'push') { const v = valueOf(s, dialOf(s), dials[Q.id]); row(t.from, t.to, 'Added: ' + q1(s.label) + ', ' + D.words[D.stops.indexOf(v)], v === 0 ? '' : v * dialOf(s).strength < 0 ? 'This is your own choice; we assumed the opposite.' : t.why); }
    else { row(t.from, t.to, 'New starting point: ' + pct(valueOf(s, dialOf(s), dials[Q.id])), t.why); }
  });
  r.once.forEach(([id, why]) => row(null, null, 'Not counted: ' + q1(by[id].label), why));
  r.moot.forEach(id => row(null, null, q1(by[id].label) + ' changes nothing now', 'The answer no longer depends on it.'));
  g('trail').hidden = !any;
  const tb = g('sum'); tb.replaceChildren();
  const tr = (cls, h, x, y) => { const t = el('tr', cls), th = el('th', '', h); th.scope = 'row'; t.append(th); if (x === undefined) { th.colSpan = 3; } else { t.append(el('td', '', x), el('td', '', y)); } tb.append(t); };
  const failed = Object.values(r.state.known).some(v => !v);
  f.parts.forEach(p => {
    const known = r.state.known[p.id], gone = known !== undefined || failed;
    if (f.parts.length > 1) { tr('ph', 'Step: ' + p.name); }
    const st = r.state.start[p.id]; tr(gone ? 'off' : '', 'Where we started', pct(p.start), gone ? 'not needed' : st === undefined ? pct(p.start) : pct(st));
    p.steps.forEach(s => { const k = r.state.keep[s.id] ?? 1; tr(gone || k === 0 ? 'off' : '', s.name, strength(s.log_lr), gone ? 'not needed' : k === 0 ? 'taken out' : k < 1 ? 'counts half' : strength(s.log_lr)); });
    if (!gone) { Q.scenarios.forEach(s => { const c = dialOf(s); if (c && c.op === 'push' && c.part === p.id && on[Q.id].includes(s.id) && !r.once.some(o => o[0] === s.id)) { tr('', s.label, 'not there', D.words[D.stops.indexOf(valueOf(s, c, dials[Q.id]))]); } }); }
    if (f.parts.length > 1) { const xs = p.steps.map(s => s.log_lr * (r.state.keep[s.id] ?? 1)).concat(r.state.push[p.id] || []); tr('', 'Chance of this step', pct(p.p), known !== undefined ? (known ? 'Yes' : 'No') : failed ? 'not needed' : pct(partP(logit(st ?? p.start), xs))); }
  });
  tr('out', f.parts.length > 1 ? 'Answer: the steps multiplied' : 'Answer', pct(f.q), pct(r.q));
}
D.questions.forEach(Q => {
  on[Q.id] = []; dials[Q.id] = {};
  Q.scenarios.forEach(s => {
    const id = Q.id + '-' + s.id, box = $('s-' + id), msg = $('m-' + id), c = dialOf(s);
    box.checked = false;
    box.addEventListener('change', () => {
      Q.scenarios.forEach(x => { $('m-' + Q.id + '-' + x.id).textContent = ''; });
      if (box.checked) {
        const next = [...on[Q.id], s.id], no = refusal(Q.scenarios.filter(x => next.includes(x.id)));
        if (no) { box.checked = false; const other = Q.scenarios.find(x => x.id === (no.a === s.id ? no.b : no.a)); msg.textContent = 'Not together with ' + q1(other.label) + '. ' + no.why; return; }
        on[Q.id] = next;
      } else { on[Q.id] = on[Q.id].filter(x => x !== s.id); }
      draw(Q);
    });
    if (c) {
      const w = $('d-' + id), dl = {st: dials[Q.id], range: w.querySelector('input'), out: w.querySelector('output'), back: w.querySelector('button')}, stops = c.op === 'push' ? D.stops : D.chances;
      fill(dl, s, c);
      dl.range.addEventListener('input', () => { const v = stops[Number(dl.range.value)]; if (v === (c.op === 'push' ? c.strength : c.p)) { delete dl.st[s.id]; } else { dl.st[s.id] = v; } fill(dl, s, c); draw(Q); });
      dl.back.addEventListener('click', () => { delete dl.st[s.id]; fill(dl, s, c); draw(Q); dl.range.focus(); });
    }
  });
  const r = $('q-' + Q.id); const show = () => D.questions.forEach(x => { $('p-' + x.id).hidden = !$('q-' + x.id).checked; });
  r.addEventListener('change', show); draw(Q); if (Q === D.questions[D.questions.length - 1]) { show(); }
});

/* ---------------------------------------------------------------- part 2 */
const net = JSON.parse(JSON.stringify(D.net)), known = {}, at = {}; net.ids.forEach((n, k) => { at[n] = k; });
const near = (a, b) => net.links.findIndex(l => (l.from === a && l.to === b) || (l.from === b && l.to === a));
function drawMap(note) {
  const now = posterior(net, known), moved = net.ids.map((n, k) => !(n in known) && Math.abs(now[k] - net.p[k]) >= 0.0005 && pct(now[k]) !== pct(net.p[k]));
  net.ids.forEach((n, k) => {
    const c = $('n-' + n), said = n in known; c.classList.toggle('mine', said);
    c.querySelector('.now').textContent = said ? (known[n] ? 'Yes' : 'No') : big(now[k]);
    c.querySelector('.was').textContent = said ? 'You decided this. It was ' + pct(net.p[k]) + '.' : moved[k] ? (now[k] > net.p[k] ? '▲ up' : '▼ down') + ' from ' + pct(net.p[k]) : Object.keys(known).length ? 'does not move' : '';
    document.querySelectorAll('input[name="k-' + n + '"]').forEach(i => { i.checked = i.value === (said ? String(known[n]) : ''); });
  });
  const alive = n => n in known || moved[at[n]];
  net.links.forEach((l, i) => { $('j-' + i).classList.toggle('live', alive(l.from) && alive(l.to)); });
  const ul = $('mapmoves'); ul.replaceChildren(); $('mapmsg').textContent = note || '';
  const any = Object.keys(known).length > 0; $('mapback').hidden = !any;
  if (!any) { ul.append(el('li', '', 'Nothing decided yet. Choose “Yes” or “No” on a card, for example on the Taiwan crisis.')); return; }
  net.ids.forEach((n, k) => {
    if (!moved[k]) { return; }
    const src = Object.keys(known).filter(x => near(n, x) >= 0), li = el('li'); li.append(el('b', '', D.short[n] + ': ' + (now[k] === 0 || now[k] === 1 ? 'was ' + pct(net.p[k]) + ', now ' + pct(now[k]) : pct(net.p[k]) + ' → ' + pct(now[k])) + '. '));
    if (src.length) { li.append(src.map(x => { const l = near(n, x); return (net.links[l].from === n && !net.links[l].fixed ? 'A clue, not an effect. ' : '') + D.reasons[l]; }).join(' ')); }
    else { const m = net.ids.find((x, j) => near(n, x) >= 0 && moved[j]); li.append('By way of ' + q1(D.short[m]) + ', which is now ' + (now[at[m]] > net.p[at[m]] ? 'likelier.' : 'less likely.')); }
    ul.append(li);
  });
  ul.append(el('li', '', ul.children.length ? 'Every other card stays where it was.' : 'No other card moves.'));
}
net.ids.forEach(n => document.querySelectorAll('input[name="k-' + n + '"]').forEach(i => i.addEventListener('change', () => {
  const old = known[n]; if (i.value === '') { delete known[n]; } else { known[n] = i.value === 'true'; }
  const r = posterior(net, known); let note = '';
  if (!Array.isArray(r)) {
    const l = net.links.findIndex(x => known[x.from] === false && known[x.to] === true && x.no === 0);
    note = 'We did not change that card. ' + (l >= 0 && D.clash[l] ? D.clash[l] : 'With these links, your answers cannot all be true together.');
    if (old === undefined) { delete known[n]; } else { known[n] = old; }
  }
  drawMap(note);
})));
$('mapback').addEventListener('click', () => { Object.keys(known).forEach(k => delete known[k]); drawMap(); document.querySelector('.net input:checked').focus(); });
net.links.forEach((l, i) => {
  const box = $('l-' + i), y = box.querySelector('.y'), n = box.querySelector('.z'), range = box.querySelector('input'), msg = box.querySelector('.msg'), back = box.querySelector('button'), first = D.net.links[i];
  const show = () => { y.textContent = pct(l.yes); n.textContent = pct(l.no); if (range) { range.value = Math.round(100 * l.yes); range.setAttribute('aria-valuetext', pct(l.yes)); back.hidden = l.yes === first.yes; } };
  const put = yes => {
    const was = [l.yes, l.no], no = solveLink(net.p[at[l.from]], net.p[at[l.to]], yes);
    msg.textContent = ''; if (no !== null) { l.yes = yes; l.no = no; }
    if (no === null || !Array.isArray(posterior(net, known))) { [l.yes, l.no] = was; msg.textContent = 'Not possible: with ' + pct(Math.min(Math.max(yes, 0.001), 0.999)) + ' here, the numbers on the cards could not all be right.'; }
    show(); drawMap();
  };
  if (range) { range.addEventListener('input', () => put(Number(range.value) / 100)); back.addEventListener('click', () => { put(first.yes); range.focus(); }); }
  show();
});
drawMap();
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _tag(kind: str) -> str:
    return '<span class="tag sure">follows from the question</span>' if kind == "logic" else '<span class="tag guess">our assumption, change it yourself</span>'


def _dial(qid: str, s: dict) -> str:
    c = M.dial(s)
    if not c:
        return ""
    push, i = c["op"] == "push", f"{qid}-{s['id']}"
    stops, v = (M.STOPS, c["strength"]) if push else (M.CHANCES, c["p"])
    k = stops.index(v)
    word = M.STOP_WORDS[k] if push else pct_text(v)
    ends = ("No", "Yes") if push else (pct_text(stops[0]), pct_text(stops[-1]))
    return (f'<div class="dial" id="d-{i}" hidden><label for="r-{i}">{"It pushes" if push else "Chance that would be left:"} <output for="r-{i}">{word}</output></label>'
            f'<div class="slide"><span aria-hidden="true">{ends[0]}</span><input type="range" id="r-{i}" min="0" max="{len(stops) - 1}" step="1" value="{k}" aria-valuetext="{word}">'
            f'<span aria-hidden="true">{ends[1]}</span></div><button type="button" hidden>Back to our assumption</button></div>')


def _scenario(f: dict, qid: str, s: dict) -> str:
    i = f"{qid}-{s['id']}"
    rule = f' <span class="rule">{M.rule_from(f, s["rule"])}: “{_e(s["rule"])}”.</span>' if s.get("rule") else ""
    return (f'<li><label class="sw"><input type="checkbox" id="s-{i}" aria-describedby="h-{i}"><b>{_e(s["label"])}</b></label>'
            f'<div class="under">{_tag(s["kind"])}<p class="says" id="h-{i}">{_e(s["says"])}{rule}</p>{_dial(qid, s)}<p class="msg" id="m-{i}" role="status"></p></div></li>')


def _panel(f: dict, q: dict) -> str:
    qid, p = q["id"], pct_text(f["q"])
    ticks = "".join(f'<i style="left:{5 * k}%"></i>' for k in range(21))
    return f"""<section class="panel" id="p-{qid}" aria-label="{_e(q['short'])}" hidden>
<h3>{_e(f['question']['text'])}</h3><p class="why">Our answer is {p}. {_e(f['because'])}</p>
<p class="src"><a href="forecasts_v04/{qid}/report.html">Read the full report</a></p>{f'<p class="dim" style="margin-top:.8rem"><b>A weak spot.</b> {_e(q["fault"])}</p>' if q.get("fault") else ""}
<div class="work"><div class="result"><div class="pair" role="status"><div class="old"><span class="t">Our forecast</span><span class="n">{p}</span></div>
<div class="new"><span class="t"></span><span class="n">{p}</span></div></div>
<div class="ruler" aria-hidden="true"><div class="track">{ticks}<span class="was" style="left:{100 * f['q']:.2f}%"></span><span class="mark" style="left:{100 * f['q']:.2f}%"></span></div>
<div class="ends"><span>0%</span><span>dotted: our forecast</span><span>100%</span></div></div>
<p class="line"></p></div>
<fieldset class="sws"><legend>What if…</legend><ul>{"".join(_scenario(f, qid, s) for s in q["scenarios"])}</ul></fieldset>
<div class="trail" hidden><h4>What moved, and why</h4><ol class="moves"></ol><p class="check"></p>
<details><summary>See the whole sum</summary><table><thead><tr><th scope="col">Piece of the forecast</th><th scope="col">In our report</th><th scope="col">Now</th></tr></thead><tbody class="sum"></tbody></table></details></div></div></section>"""


def _node(n: dict, p: float, short: str, by: str) -> str:
    i, ours = n["id"], "forecast" in n
    kind = "One of our five forecasts" if ours else "An event behind them; " + ("a market’s price" if n["from"] == "market" else "our assumption")
    radio = "".join(f'<label><input type="radio" name="k-{i}" value="{v}"{" checked" if not v else ""}>{t}</label>' for v, t in (("", "Unknown"), ("true", "Yes"), ("false", "No")))
    return (f'<div role="group" aria-label="{_e(short)}" class="node{"" if ours else " behind"}" id="n-{i}"><span class="k">{kind}</span><h3>{_e(short)}</h3>'
            f'<span class="k">{_e(by)}</span><span class="n now">{pct_text(p)}</span><span class="was"></span><div class="tri">{radio}</div></div>')


def _map(net: dict, links: dict, short: dict, by: dict) -> str:
    nodes, p = {n["id"]: n for n in links["nodes"]}, dict(zip(net["ids"], net["p"]))

    def row(ids):
        out = [_node(nodes[ids[0]], p[ids[0]], short[ids[0]], by[ids[0]])]
        for a, b in zip(ids, ids[1:]):
            k = next(k for k, x in enumerate(net["links"]) if {x["from"], x["to"]} == {a, b})
            out += [f'<div class="join" id="j-{k}"><span><span class="vh">link </span>{k + 1}</span></div>', _node(nodes[b], p[b], short[b], by[b])]
        return "".join(out)
    one, two, three = links["rows"]   # four cards; two and two below them
    return f'<div class="net">{row(one)}<div class="gap brk"></div>{row(two)}<div class="gap"></div>{row(three)}</div>'


def _link(k: int, x: dict, raw: dict, short: dict) -> str:
    a, b, fixed = short[x["from"]], short[x["to"]], x["fixed"]
    note = '<p class="dim">Nothing to choose here: the “No” is a rule, and the other number then follows from the two cards.</p>' if fixed else \
        (f'<label class="dim" for="lr-{k}">Move the first number. The second follows, because the cards must keep their numbers.</label>'
         f'<input type="range" id="lr-{k}" min="0" max="100" step="1" value="{round(100 * x["yes"])}"><button type="button" hidden>Back to our assumption</button>')
    return (f'<li class="lk" id="l-{k}"><span class="no" aria-label="Link {k + 1}">{k + 1}</span><div><h4>{_e(raw["title"])}</h4><p>{_e(raw["reason"])}</p>{_tag(raw["kind"]) if not fixed else _tag("logic")}</div>'
            f'<div class="two2"><p class="dim">Chance of “{_e(b)}”</p><div><span class="n y">{pct_text(x["yes"])}</span><span>if “{_e(a)}” is a Yes</span></div>'
            f'<div><span class="n z">{"No" if fixed else pct_text(x["no"])}</span><span>if it is a No</span></div>{note}<p class="msg" role="status"></p></div></li>')


def _known(forecasts: dict, scenarios: dict) -> str:
    """The day up to which each forecast knew the news; one that was made later than most is named."""
    at: dict = {}
    for q in scenarios["questions"]:
        at.setdefault(str(forecasts[q["id"]]["as_of"])[:10], []).append(q["short"])
    usual = max(at, key=lambda d: len(at[d]))
    later = "; ".join(f"{', '.join(names)}: {day(d)}" for d, names in sorted(at.items()) if d != usual)
    return f"News and prices up to {day(usual)}" + (f" ({later})" if later else "")


def render(forecasts: dict, scenarios: dict, links: dict) -> str:
    M.check_scenarios(forecasts, scenarios)
    net = M.build_net(forecasts, scenarios, links)
    qs = {q["id"]: q for q in scenarios["questions"]}
    short = {n["id"]: qs[n["forecast"]]["short"] if "forecast" in n else n["short"] for n in links["nodes"]}
    by = {n["id"]: qs[n["forecast"]]["by"] if "forecast" in n else n["by"] for n in links["nodes"]}
    pick = "".join(f'<label><input type="radio" name="q" id="q-{q["id"]}"{" checked" if k == 0 else ""}><span class="n">{pct_text(forecasts[q["id"]]["q"])}</span><span class="t">{_e(q["short"])}, {_e(q["by"])}</span></label>'
                   for k, q in enumerate(scenarios["questions"]))
    says = " ".join(f"{_e(n['short'])}: {_e(n['says'])}" for n in links["nodes"] if "says" in n)
    data = {"forecasts": {i: {"kind": f["kind"], "q": f["q"], "parts": [{"id": p["id"], "name": p["name"], "start": p["start"], "p": p["p"], "steps": [{k: s[k] for k in ("id", "name", "log_lr")} for s in p["steps"]]}
                                                                          for p in f["parts"]]} for i, f in forecasts.items()},
            "questions": [{"id": q["id"], "scenarios": [{k: s[k] for k in ("id", "label", "changes", "not_with", "once_with") if k in s} for s in q["scenarios"]]} for q in scenarios["questions"]],
            "stops": M.STOPS, "words": M.STOP_WORDS, "chances": M.CHANCES, "net": net, "short": short,
            "reasons": [k["reason"] for k in links["links"]], "clash": [k.get("clash") for k in links["links"]]}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    body = f"""<header class="top"><div class="dateline"><span>Five forecasts about Australia and China</span><span>{_e(_known(forecasts, scenarios))}</span></div>
<h1>What if?</h1><p class="lead">Pick a forecast, switch on something that might happen, and see how our number changes and why.</p>
<p class="notice"><b>These are experimental forecasts by a student project, made with AI.</b> No outcome is known yet, so nobody can say how good these numbers are.</p></header>
<section class="sec"><h2>Switch something on</h2>
<div class="kinds"><p>{_tag("logic")} The question’s own rules decide what this does. There is nothing to guess.</p>
<p>{_tag("assumption")} An AI assistant chose how strongly this counts. It did not measure it. Move the slider if you disagree.</p></div>
<fieldset class="pick"><legend class="vh">Choose a forecast</legend>{pick}</fieldset>
{"".join(_panel(forecasts[q["id"]], q) for q in scenarios["questions"])}</section>
<section class="sec"><h2>If one thing changes, what else does?</h2>
<p>The five forecasts are not all separate. Each solid card is one of them; a dashed card is an event behind them. Decide how one turns out, and the cards joined to it move.</p>
<p><b>A line does not mean that one thing causes the other.</b> It means that knowing one should change what you expect of the other. It works backwards too: if Beijing did announce a trade measure, a crisis over Taiwan would be likelier, because a crisis is one of the things that could lead to it.</p>
{_map(net, links, short, by)}
<div class="mapout"><h3>What moves</h3><div aria-live="polite"><p class="msg" id="mapmsg"></p><ul id="mapmoves"></ul></div><button type="button" id="mapback" hidden>Set every card back to unknown</button></div>
<h3 class="sub">The five lines, and why we drew them</h3><p class="dim">An AI assistant wrote these links. They are assumptions, not estimates from data. The code only checks that they fit the numbers on the cards.</p>
<ol class="links">{"".join(_link(k, x, raw, short) for k, (x, raw) in enumerate(zip(net["links"], links["links"])))}</ol>
<h3 class="sub">Lines we left out, and why</h3><ul class="leftout2">{"".join(f"<li><b>{_e(x['pair'])}.</b> {_e(x['why'])}</li>" for x in links["left_out"])}</ul></section>
<footer class="foot"><p>The three events behind the forecasts: {says}</p>
<p>How the switches work: each forecast starts from past cases or a market price, and every piece of evidence then pushes it up or down. A switch changes those pieces and does the same sum again. A switch does not count its own fact twice: when an event happens, the evidence that it might happen is taken out. Inside the reports themselves, some steps do overlap.</p>
<p>Moving a slider in the first part does not change the map; the map has its own sliders. Nobody who is named here has endorsed this page.</p></footer>"""
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">'
            f'<title>What if? Five forecasts about Australia and China</title><style>{BASE}{BROADSHEET}{CSS}</style></head><body class="broadsheet"><main>{body}</main>'
            f'<script type="application/json" id="data">{blob}</script><script>{M.WHATIF_JS}{PAGE_JS}</script></body></html>\n')
