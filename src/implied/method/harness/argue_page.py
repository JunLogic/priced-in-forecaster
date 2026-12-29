"""The page "Argue with it" of the local web app: our number and the reader's, large, side by side (docs/method/ARGUE.md).

    argue_page(rid, state, readers, token) -> html

The reader goes first: until the reader has answered every step and asks for the comparison (or skips this), the page shows the facts, and none of our
numbers, our readings, our names for the steps or marks of our choice. The look is the report's own (``report_css``). All text from a record, a reader or a model is written with ``textContent``. The page does no
sums: every number arrives from ``argue.compute`` on the server.
"""

from __future__ import annotations

import html
import json

from .argue import CHOICE_WORDS, MAX_SAID, MAX_SOURCE, START_CHOICES
from .report_css import BASE, DESIGN_CSS

__all__ = ["argue_page"]

CSS = r"""
main{max-width:1180px} h1{font-size:clamp(27px,3.4vw,42px);margin:26px 0 6px;max-width:24em} [hidden]{display:none!important}
.duo{display:grid;grid-template-columns:auto auto minmax(0,1fr);gap:0 56px;align-items:end;margin:26px 0 30px;padding-bottom:24px;border-bottom:1px solid var(--ink)}
.duo .n{display:block;font-size:clamp(84px,12.5vw,150px);line-height:.86;letter-spacing:-.045em;font-weight:600} .duo .n.long{font-size:clamp(34px,5vw,60px);line-height:1;letter-spacing:-.02em}
.duo .t{display:block;font-family:var(--ui);font-size:15px;font-weight:600;margin-bottom:10px} .duo .we .n{color:var(--dim)} .duo .we .t{color:var(--dim)}
#gap{font-family:var(--display);font-size:1.28em;line-height:1.3;font-weight:600;margin:0;max-width:20em} .honest{font-family:var(--ui);font-size:14px;line-height:1.45;color:var(--dim);margin-top:.7em;max-width:34em}
.desk{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,460px);gap:0 56px;align-items:start} .rec{grid-column:1;grid-row:1} .box{grid-column:2;grid-row:1}
.desk h2{font-family:var(--display);font-weight:600;font-size:29px;line-height:1.15;border-top:3px solid var(--ink);padding-top:11px;margin-bottom:14px} .box h3{font-family:var(--display);font-size:1.18em;font-weight:600;line-height:1.25}
.box,.hint,.lab,.st,.rec .full{font-family:var(--ui)} .box{font-size:16px} .lab{display:block;font-size:14px;font-weight:600;margin:14px 0 5px} .lab i{font-weight:400;font-style:normal;color:var(--dim)} .hint{font-size:14px;line-height:1.45;color:var(--dim);margin-top:.6em}
textarea,select,.box input[type=text],.box input[type=number]{font:inherit;width:100%;padding:.55em .6em;border:1px solid var(--ink);background:var(--bg);color:var(--ink);border-radius:2px} textarea{min-height:5.4em;resize:vertical;font-size:17px;line-height:1.4} .box input[type=number]{width:5em}
.btns{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px} .btns button{margin:0;min-height:44px;padding:.5em 1em;font-size:16px} button.main{background:var(--ink);color:var(--bg);font-weight:600} button.main:hover{background:var(--accent)} button:disabled{opacity:.45;cursor:default}
.card{border:2px solid var(--accent);padding:16px 16px 18px;margin-top:20px} .card .why{margin-top:.5em;line-height:1.45} .card .scale{margin-top:1.5em} .card .chips{margin-top:.5em} .card .lab{margin-top:14px}
.fromto{font-size:16px;margin-top:.7em} .fromto b{white-space:nowrap}
#msg{margin-top:12px;border-left:4px solid var(--accent);padding-left:.8em;line-height:1.45}
.mine{margin-top:30px} .mine li{border-top:1px solid var(--rule);padding:12px 0} .mine .row{display:flex;justify-content:space-between;gap:12px;align-items:baseline} .mine .num2{font-family:var(--display);font-size:27px;line-height:1.1;font-weight:600;white-space:nowrap} .mine .num2 s{text-decoration:none;font-weight:400;color:var(--dim)}
.mine .said2{font-family:var(--text);font-size:17px;line-height:1.4;margin-top:4px} .mine .small{font-size:14px;line-height:1.45;color:var(--dim);margin-top:4px} .mine button{margin:0;padding:.3em .8em;min-height:36px} .mine h4{font-family:var(--ui);font-size:16px;margin:0}
#pieces{margin-top:4px} #pieces li{font-size:15px} .tag{margin-left:0}
.rec .full{font-size:15px;margin-bottom:18px} .rec h3{font-family:var(--display);font-size:1.4em;font-weight:600;line-height:1.2;border-top:1px solid var(--ink);padding-top:14px;margin-top:26px} .rec .partq{font-family:var(--ui);font-size:15px;color:var(--dim);margin:4px 0 6px}
.rec li{padding:18px 0;border-top:1px solid var(--rule)} .rec li:first-child{border-top:0;padding-top:4px} .rec li.changed{border-left:4px solid var(--accent);padding-left:14px} .rec p{font-size:.94em;line-height:1.5}
.st{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center;font-size:15px;margin-top:9px} .st b{font-weight:600} .st .y{color:var(--accent)} .st button{margin:0 0 0 auto;min-height:36px;font-size:14px;padding:.3em .8em}
.alert,.notice{margin-top:16px;font-size:.9em}
body.blind .seen,body:not(.blind) .first{display:none!important} .quiet{border:0;background:none;padding:.3em 0;margin:0;text-decoration:underline;text-underline-offset:.2em;font-size:15px;text-align:left} .quiet:hover{background:none;color:inherit;text-decoration-thickness:2px}
.rec .pickone{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin-top:10px;font-family:var(--ui);font-size:15px} .rec .pickone select{width:auto;max-width:100%;min-height:44px;font-weight:600;font-size:16px} .rec .pickone input{font:inherit;width:4.6em;padding:.5em;min-height:44px;border:1px solid var(--ink);background:var(--bg);color:var(--ink)} .rec .answered select{border:2px solid var(--accent)}
.blind .rec li p{font-size:1em} #go2{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin-top:14px} #go2 button{margin:0;min-height:44px}
@media screen and (max-width:900px){.duo{gap:0 34px;grid-template-columns:auto auto} .duo .say{grid-column:1/-1;margin-top:20px} .desk{grid-template-columns:minmax(0,1fr)} .rec,.box{grid-column:1;grid-row:auto} .rec{margin-top:52px} body:not(.blind) .desk .box{order:-1} .blind .desk .box{margin-top:44px;order:1}}
@media screen and (max-width:720px){.duo{margin:20px 0 24px;gap:0 26px} .duo .n{font-size:min(21vw,92px)} .duo .n.long{font-size:30px} .btns button{flex:1 1 auto} .st button{margin-left:0}}
"""

BODY = """<main><header class="top"><p class="dateline"><span><a href="/">Priced In</a> · Argue with it</span> <span id="made"></span></p><h1 id="q"></h1><div id="notes"></div>
<div class="duo" id="duo" aria-live="polite"><div class="you"><span class="t">Your number</span><span class="n" id="yours"></span></div><div class="we" id="webox"><span class="t">Our number</span><span class="n" id="ours"></span></div>
<div class="say"><p id="gap"></p><div id="go2"><button type="button" class="main first" id="count" hidden>See my number</button><button type="button" class="main first" id="compare" hidden>Compare with ours</button><button type="button" class="quiet first" id="skip">Skip this and show your forecast</button><button type="button" class="quiet seen" id="fresh">Hide our answers and make your own forecast first</button></div>
<p class="honest first">Our number and our reading of the facts are hidden, because seeing them first can pull yours towards them. If you have already seen our number somewhere else, that can still happen.</p>
<p class="honest seen">Your number is yours, not our forecast, and we do not say that it is better. It only shows what follows if you count the evidence your way. Our forecast and its record stay as they are.</p></div></div></header>
<div class="desk"><section class="box"><h2><span class="seen">Tell us where you disagree</span><span class="first">Or say it in your own words</span></h2>
<label class="lab" for="said"><span class="seen">In your own words, one point at a time</span><span class="first">One point at a time. We look for the fact it is about.</span></label><textarea id="said" maxlength="__MAX__" placeholder="For example: The company will agree to sell."></textarea>
<label class="lab" for="source">Where do you know it from? <i>(optional; without it we call it your assumption)</i></label><input type="text" id="source" maxlength="__MAXS__">
<label class="lab" for="model">Who reads your sentence?</label><select id="model"></select>
<div class="btns"><button type="button" class="main" id="go">Suggest a change</button><button type="button" class="seen" id="hand">Choose the step myself</button></div>
<p class="hint">The AI model only suggests which step your sentence is about and how strongly it counts, and it is often wrong. You decide. Ordinary code does the sums.</p>
<p id="msg" role="status" hidden></p>
<div class="card" id="card" hidden><h3 id="ctitle"></h3><p class="why" id="cwhy" hidden></p>
<label class="lab" for="target">Which part changes?</label><select id="target"></select><p class="fromto" id="fromto"></p>
<fieldset><legend class="vh">How strongly does it count, in your view?</legend><div id="pick"></div></fieldset>
<p class="hint seen">We show the new number only after you accept, so that you weigh the evidence and not the result.</p>
<div class="btns"><button type="button" class="main" id="accept">Accept this change</button><button type="button" id="drop">Leave it</button></div></div>
<div class="mine" id="extra" hidden><h2>Your extra points</h2><ol id="extras"></ol></div>
<div class="mine" id="mine" hidden><h2>Your changes</h2><ol id="changes"></ol><button type="button" id="all">Undo all, back to our answers</button></div>
<div class="mine" id="split" hidden><h2>What makes the difference</h2><ul id="pieces"></ul><p class="hint">The pieces add up to the whole difference between your number and ours.</p></div>
</section><section class="rec"><h2><span class="seen">The steps of our forecast</span><span class="first">What do these facts tell you?</span></h2><p class="full first">Each fact: does it point to Yes or to No, and how strongly? “I don’t know” counts as no effect.</p><p class="full seen"><a id="full" target="_blank" rel="noopener">Read the full report</a></p><div id="parts"></div></section></div></main>"""

JS = r"""
(function () {
  const D = JSON.parse(document.getElementById('data').textContent), $ = id => document.getElementById(id);
  let S = D.state, P = null, busy = false;
  // The reader's own forecast comes first. A: the reader's answers by target; N: the reader's extra points; done: S holds exactly these answers
  const KEY = 'priced-in-argue:' + D.id; let kept = null; try { kept = JSON.parse(sessionStorage.getItem(KEY)); } catch (e) { /* no storage: start fresh */ }
  let blind = kept ? kept.blind === true : !S.changes.length, A = (blind && kept && kept.A) || {}, N = (blind && kept && kept.N) || [], done = false;
  const keep = () => { try { sessionStorage.setItem(KEY, JSON.stringify({blind, A, N})); } catch (e) { /* the page works without it */ } };
  const asked = () => S.targets.filter(t => t.kind !== 'new'), DK = 'I don’t know';
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined && text !== null) e.textContent = text; if (cls) e.className = cls; return e; };
  const tidy = s => String(s).replace(/(\w)'(?=\w)/g, '$1’');
  const big = (id, t) => { $(id).textContent = t; $(id).classList.toggle('long', t.length > 4); };
  const post = (what, body) => fetch('/api/argue/' + encodeURIComponent(D.id) + '/' + what, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Token': D.token}, body: JSON.stringify(body)}).then(r => r.json());
  const say = t => { $('msg').hidden = !t; $('msg').textContent = t || ''; };
  const target = id => S.targets.find(t => t.id === id);
  const label = t => (t.kind === 'step' ? t.id.slice(5) + '. ' : '') + tidy(t.name);

  const hasOurs = t => /\d%/.test(t);  // a warning that names a number of ours waits for the comparison
  function drawBlind() {
    const all = asked(), n = all.filter(t => A[t.id]).length, full = n === all.length;
    big('yours', done ? S.yours : '?'); $('ours').textContent = ''; $('webox').hidden = true; $('q').textContent = tidy(S.question); $('made').textContent = 'The facts are from before ' + S.made;
    $('gap').textContent = done ? 'This is what your answers add up to.' : full ? 'You have answered everything.' : n ? n + ' of ' + all.length + ' answered. Your number appears after the last one.' : 'Answer these ' + all.length + ' questions, then see your own number.';
    $('count').hidden = !full || done; $('compare').hidden = !done; $('mine').hidden = $('split').hidden = true;
    const notes = $('notes'); notes.textContent = ''; S.alerts.filter(a => !hasOurs(a)).forEach(a => notes.append(el('p', 'Warning. ' + tidy(a), 'alert')));
    const box = $('parts'); box.textContent = '';
    S.parts.forEach(p => {
      if (p.name) { box.append(el('h3', tidy(p.name))); if (p.given) box.append(el('p', 'Suppose that the link before it has happened.', 'partq')); }
      const ul = el('ol');
      p.rows.forEach(r => {
        const li = el('li'), lab = el('label', null, 'pickone'), sel = el('select'), start = r.kind === 'start', own = el('input'), cur = A[r.target] ? A[r.target].strength : '', add = (v, t) => { const o = el('option', t); o.value = v; sel.append(o); };
        if (start) { li.append(el('h4', 'Before any news: how often do things like this happen?'), el('p', tidy(r.fact))); } else { const q = el('p'); q.append(el('b', r.target.slice(5) + '. '), tidy(r.fact)); li.append(q); }
        add('', 'choose an answer'); if (start) { D.starts.forEach(s => add(s[1], s[1] + ' (' + s[0] + '%)')); } else { D.words.forEach(w => add(w, w)); add(DK, DK); }
        sel.value = cur; if (sel.selectedIndex < 0) sel.value = ''; lab.append(start ? 'Your answer: ' : 'This points to: ', sel); li.append(lab);
        sel.onchange = () => { if (sel.value) A[r.target] = {strength: sel.value}; else delete A[r.target]; done = false; keep(); refocus(r.target, drawBlind); }; sel.dataset.t = r.target;
        if (start) {
          own.type = 'number'; own.min = 1; own.max = 99; own.setAttribute('aria-label', 'Or your own number, in percent'); own.value = /%$/.test(cur) ? parseInt(cur, 10) : ''; const l2 = el('span', 'or your own number: '); l2.append(own, ' %'); const w = el('div', null, 'pickone'); w.append(l2); li.append(w);
          own.onchange = () => { if (/^[1-9]\d?$/.test(own.value)) A[r.target] = {strength: own.value + '%'}; else if (/%$/.test(cur)) delete A[r.target]; done = false; keep(); drawBlind(); };
        }
        if (cur) li.className = 'answered'; if (A[r.target] && A[r.target].said) li.append(el('p', '“' + tidy(A[r.target].said) + '”', 'said2')); ul.append(li);
      });
      box.append(ul);
    });
    const ex = $('extras'); ex.textContent = ''; $('extra').hidden = !N.length;
    N.forEach((c, i) => { const li = el('li'), row = el('div', null, 'row'), b = el('button', 'Remove'); b.type = 'button'; b.onclick = () => { N.splice(i, 1); done = false; keep(); drawBlind(); }; row.append(el('span', '“' + tidy(c.said) + '”: ' + c.strength, 'said2'), b); li.append(row); ex.append(li); });
  }
  function refocus(t, f) { f(); const e = document.querySelector('select[data-t="' + t + '"]'); if (e) e.focus({preventScroll: true}); }
  // the reader's answers go to the server as changes; an answer in our own words is no change
  async function settle() {
    if (S.changes.length && !(await act('undo', {}))) return;
    for (const t of asked()) {
      const a = A[t.id], w = a.strength === DK ? 'no effect' : a.strength; if (w === t.ours || w === t.ours_shown) continue;
      if (!(await act('accept', {...a, target: t.id, strength: w}))) return;
    }
    for (const c of N) { if (!(await act('accept', c))) return; }
    done = true; draw(); $('compare').focus({preventScroll: true});
  }
  function look(on) { blind = on; if (on) { A = {}; N = []; done = false; } close(); say(''); keep(); draw(); scrollTo(0, 0); }

  function draw() {
    document.body.classList.toggle('blind', blind); if (blind) { drawBlind(); return; }
    $('webox').hidden = false; $('extra').hidden = true;
    big('yours', S.yours); big('ours', S.ours); $('gap').textContent = tidy(S.gap); $('q').textContent = tidy(S.question); $('made').textContent = 'Our forecast was made on ' + S.made;
    const notes = $('notes'); notes.textContent = '';
    S.alerts.forEach(a => notes.append(el('p', 'Warning. ' + tidy(a), 'alert'))); if (S.notice) notes.append(el('p', 'Please note. ' + tidy(S.notice), 'notice'));
    const box = $('parts'); box.textContent = '';
    S.parts.forEach(p => {
      if (p.name) { box.append(el('h3', tidy(p.name))); box.append(el('p', (p.given ? 'If the link before it has happened. ' : '') + (p.ours === p.yours ? 'We say ' + p.ours + '.' : 'We say ' + p.ours + ', you say ' + p.yours + '.'), 'partq')); }
      const ul = el('ol');
      p.rows.forEach(r => {
        const li = el('li', null, r.changed ? 'changed' : ''), st = el('div', null, 'st'), b = el('button', r.kind === 'start' ? 'Change the start' : 'Change this step'), w = el('span'), h = el('h4');
        if (r.kind === 'step') { h.append(el('span', r.target.slice(5) + '. ', 'num')); h.append(tidy(r.name)); } else { h.textContent = 'Where we started'; }
        li.append(h, el('p', tidy(r.learned) + (r.why ? ' ' + tidy(r.why) : '')));
        w.append('We say: ', el('b', r.ours)); st.append(w);
        if (r.changed) { const y = el('span', null, 'y'); y.append('You say: ', el('b', r.yours)); st.append(y); }
        b.type = 'button'; b.onclick = () => { manual(r.target); $('card').scrollIntoView({block: 'nearest'}); $('target').focus({preventScroll: true}); }; st.append(b); li.append(st); ul.append(li);
      });
      box.append(ul);
    });
    const cs = $('changes'); cs.textContent = ''; $('mine').hidden = !S.changes.length;
    S.changes.forEach(c => {
      const li = el('li'), row = el('div', null, 'row'), n = el('span', null, 'num2'), b = el('button', 'Undo');
      if (c.before === c.after) { n.textContent = 'stays at ' + c.after; } else { n.append(el('s', c.before + ' '), el('span', '→'), ' ' + c.after); }
      n.setAttribute('aria-label', 'from ' + c.before + ' to ' + c.after);
      b.type = 'button'; b.setAttribute('aria-label', 'Undo change ' + c.id); b.onclick = () => act('undo', {change: c.id}); row.append(n, b); li.append(row);
      li.append(el('h4', label({kind: c.target.slice(0, 4) === 'step' ? 'step' : '', id: c.target, name: c.name})));
      if (c.said) li.append(el('p', '“' + tidy(c.said) + '”', 'said2'));
      li.append(el('p', 'From ' + c.from + ' to ' + c.to + '. ' + c.label + (c.source ? ': ' + c.source : '') + '. ' + c.by[0].toUpperCase() + c.by.slice(1).replace('ollama:', '').replace('claude:', 'Claude ') + '.', 'small')); cs.append(li);
    });
    const ps = $('pieces'), top = Math.max(...S.pieces.map(p => Math.abs(p.points)), 1e-9); ps.textContent = ''; $('split').hidden = !S.pieces.length;
    S.pieces.forEach(p => { const li = el('li'), b = el('span', null, 'pb ' + (p.points > 0 ? 'up' : 'down')), i = el('i'); i.style.width = (50 * Math.abs(p.points) / top).toFixed(1) + '%'; b.append(i); li.append(el('span', tidy(p.name)), el('span', p.text, 'pv'), b); ps.append(li); });
  }

  // the card: a suggestion of the model, or the reader's own choice; the same controls for both
  function options(id) {
    const t = target(id), box = $('pick'); box.textContent = '';
    const have = P && P.target === id ? P.strength : blind && A[id] ? A[id].strength : null;
    if (t.kind === 'start') {
      box.className = 'chips';
      [...(blind ? [] : ['as in the report']), ...D.starts.map(s => s[1])].forEach(w => { const l = el('label', null, 'chip'), i = el('input'), c = D.starts.find(s => s[1] === w); i.type = 'radio'; i.name = 'str'; i.value = w; i.checked = w === have; l.append(i, el('span', w + (!blind && w === t.ours ? ' (' + t.ours_shown + ', as we count it)' : c ? ' (' + c[0] + '%)' : ''))); box.append(l); });
      const o = el('label', 'or your own number: ', 'own'), n = el('input'); n.type = 'number'; n.min = 1; n.max = 99; n.id = 'ownp'; n.setAttribute('aria-label', 'Your own starting point, in percent'); o.append(n, '%'); box.append(o);
    } else {
      box.className = 'scale';
      D.words.forEach(w => { const l = el('label', null, !blind && w === t.ours && t.kind === 'step' ? 'ours' : ''), i = el('input'); i.type = 'radio'; i.name = 'str'; i.value = w; i.checked = w === have; l.append(i, el('span', null, 'dot'), el('span', w, 'w')); box.append(l); });
    }
    box.querySelectorAll('input').forEach(i => i.addEventListener('input', () => { if (i.type === 'number') { box.querySelectorAll('input[type=radio]').forEach(r => { r.checked = false; }); } else if ($('ownp')) { $('ownp').value = ''; } ready(); }));
    ready();
  }
  const chosen = () => { const o = $('ownp'); if (o && o.value !== '') return /^[1-9]\d?$/.test(o.value) ? o.value + '%' : ''; const r = document.querySelector('input[name=str]:checked'); return r ? r.value : ''; };
  function ready() {
    const t = target($('target').value), s = chosen(), f = $('fromto'); f.textContent = '';
    if (blind) {  // "more likely" would be measured from our own answer, so here the page only repeats the reader's choice
      if (s) f.append('You say: ', el('b', s), P ? '. Is that what you mean? If not, move the dot.' : '.');
      $('accept').disabled = !s || (t.kind === 'new' && (s === 'no effect' || !$('said').value.trim())); return;
    }
    if (t.kind === 'new') { f.append('A new point for your version.' + (s ? ' It points: ' : ' Which way does it point?')); if (s) f.append(el('b', s)); }
    else { f.append('It counts now as ', el('b', t.shown)); if (s && s !== t.words) f.append('. In your version: ', el('b', s)); f.append('.'); }
    const way = t.up.includes(s) ? 'more' : t.down.includes(s) ? 'less' : ''; if (way) f.append(' This makes a Yes ', el('b', way + ' likely'), (P ? '. Is that what you mean? If not, move the dot.' : '.'));
    $('accept').disabled = !s || (t.kind !== 'new' && s === t.words) || (t.kind === 'new' && (s === 'no effect' || !$('said').value.trim()));
    if (t.kind === 'new' && !$('said').value.trim()) f.append(' Write your point in the box above first.');
  }
  function open(id) {
    const sel = $('target'); sel.textContent = ''; S.targets.forEach(t => { const r = blind && t.kind === 'step' ? S.parts.flatMap(p => p.rows).find(x => x.target === t.id) : null, o = el('option', r ? t.id.slice(5) + '. ' + tidy(r.fact).slice(0, 90) : label(t)); o.value = t.id; sel.append(o); }); sel.value = id; $('card').hidden = false; options(id);
  }
  function manual(id) { P = null; say(''); $('ctitle').textContent = 'Your own choice'; $('cwhy').hidden = true; open(id || (S.targets.find(t => t.kind === 'step') || S.targets[0]).id); }
  function close() { P = null; $('card').hidden = true; }
  async function act(what, body) {
    try { const r = await post(what, body); if (r.error) { say(r.error[0].toUpperCase() + r.error.slice(1) + '.'); return false; } S = r; say(''); close(); draw(); return true; }
    catch (e) { say('The app has stopped. Start it again the way you started it.'); return false; }
  }
  $('go').onclick = async () => {
    const said = $('said').value.trim(); if (!said) { say('Write a sentence first.'); $('said').focus(); return; }
    if ($('model').value === '') { manual(); return; }
    if (busy) return; busy = true; $('go').disabled = true; close(); say('Reading your sentence. This can take up to a minute; you can also choose the step yourself now.');
    let r; try { r = await post('propose', {said, model: $('model').value}); } catch (e) { r = {error: 'the app has stopped: start it again the way you started it'}; }
    busy = false; $('go').disabled = false;
    if (!$('card').hidden) return;  // the reader went on by hand in the meantime
    if (r.error) { say(r.error[0].toUpperCase() + r.error.slice(1) + '.'); return; }
    if (r.kind === 'manual') { manual(); say(r.message); return; }
    if (!r.target) { say(r.message + ' The model’s reason: ' + tidy(r.why) + ' You can still choose a step yourself.'); return; }
    P = r; P.said = said; say(''); $('ctitle').textContent = 'Suggested change'; $('cwhy').hidden = false; $('cwhy').textContent = tidy(r.why) + (r.same && !blind ? ' Your version already counts it this way, so nothing would change.' : ''); open(r.target); $('card').scrollIntoView({block: 'nearest'});
  };
  $('hand').onclick = () => manual(); $('drop').onclick = () => { close(); say(''); };
  $('target').onchange = () => options($('target').value); $('said').addEventListener('input', () => { if (!$('card').hidden) ready(); });
  $('accept').onclick = async () => {
    const b = {target: $('target').value, strength: chosen(), said: $('said').value.trim(), source: $('source').value.trim()};
    if (P && b.said === P.said) { b.model = P.model; b.edited = b.target !== P.target || b.strength !== P.strength; b.why = b.edited ? '' : P.why; }
    if (blind) {
      if (target(b.target).kind === 'new') N.push(b); else A[b.target] = b;
      done = false; keep(); close(); say(''); $('said').value = ''; $('source').value = ''; drawBlind(); $('duo').scrollIntoView({block: 'nearest'}); return;
    }
    if (await act('accept', b)) { $('said').value = ''; $('source').value = ''; $('duo').scrollIntoView({block: 'nearest'}); }
  };
  $('all').onclick = () => act('undo', {});
  $('count').onclick = settle; $('compare').onclick = () => look(false); $('skip').onclick = () => look(false); $('fresh').onclick = async () => { if (!S.changes.length || await act('undo', {})) look(true); };
  const nice = m => m.startsWith('ollama:') ? 'The small AI model on this computer (' + m.slice(7) + ')' : 'Claude ' + m.slice(7) + ' (uses your Claude plan)';
  D.readers.models.forEach(m => { const o = el('option', nice(m)); o.value = m; $('model').append(o); }); const o = el('option', 'No AI: I choose the step myself'); o.value = ''; $('model').append(o);
  if (!D.readers.models.some(m => m.startsWith('ollama:')) || D.readers.busy) { $('model').value = ''; }
  if (D.readers.busy) { say(D.readers.busy + ' You can choose the step yourself: the sums are the same.'); }
  $('full').href = '/report/' + encodeURIComponent(D.id); draw();
})();
"""


def argue_page(rid: str, state: dict, readers: dict, token: str) -> str:
    data = json.dumps({"id": rid, "state": state, "readers": readers, "token": token, "words": CHOICE_WORDS, "starts": START_CHOICES}, ensure_ascii=False)
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">'
            f'<title>Argue with it: {html.escape(state["question"])}</title><style>{BASE}{DESIGN_CSS["broadsheet"]}{CSS}</style></head><body class="broadsheet">'
            f'{BODY.replace("__MAXS__", str(MAX_SOURCE)).replace("__MAX__", str(MAX_SAID))}<script type="application/json" id="data">{data.replace("<", chr(92) + "u003c")}</script><script>{JS}</script></body></html>')
