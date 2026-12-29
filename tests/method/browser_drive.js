// Opens a page in headless Edge or Chrome and runs steps in it: node browser_drive.js <browser> <url> <width> <profile folder>, the steps as a JSON list on stdin.
// A step is an expression to evaluate, or "SEEN": the title, the visible text and everything a screen reader is told. Prints the results as JSON.
const {spawn} = require('child_process');
const [, , exe, url, width, profile] = process.argv;
const steps = JSON.parse(require('fs').readFileSync(0, 'utf8'));
(async () => {
  const p = spawn(exe, ['--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--disable-extensions', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank'], {stdio: ['ignore', 'ignore', 'pipe']});
  setTimeout(() => { p.kill(); console.error('too slow'); process.exit(3); }, 80000).unref();
  const port = await new Promise(r => { let b = ''; p.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/[^:]+:(\d+)\//); if (m) r(m[1]); }); });
  let tab; while (!tab) { tab = (await (await fetch('http://127.0.0.1:' + port + '/json')).json()).find(t => t.type === 'page'); }
  const ws = new WebSocket(tab.webSocketDebuggerUrl), wait = {}, errors = []; let id = 0, loaded; const load = new Promise(r => { loaded = r; });
  await new Promise(r => { ws.onopen = r; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) wait[m.id](m); else if (m.method === 'Page.loadEventFired') loaded(); else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text); };
  const send = (method, params = {}) => new Promise((r, no) => { wait[++id] = m => m.error ? no(new Error(m.error.message)) : r(m.result); ws.send(JSON.stringify({id, method, params})); });
  const run = async x => { const r = await send('Runtime.evaluate', {expression: x, returnByValue: true, awaitPromise: true}); if (r.exceptionDetails) throw new Error(x.slice(0, 80) + ': ' + r.exceptionDetails.exception?.description); return r.result.value ?? null; };
  await send('Page.enable'); await send('Runtime.enable'); await send('Accessibility.enable');
  await send('Emulation.setDeviceMetricsOverride', {width: Number(width), height: 900, deviceScaleFactor: 1, mobile: Number(width) < 700});
  await send('Page.navigate', {url}); await load; const out = [];
  // (InlineTextBox: one line of a text that wraps. Its whole text is another node; the piece "ours" of "Compare with ours" is nothing that anybody hears.)
  for (const s of steps) {
    if (s !== 'SEEN') { out.push(await run(s)); continue; }
    const ax = (await send('Accessibility.getFullAXTree')).nodes.filter(n => !n.ignored && n.role?.value !== 'InlineTextBox').flatMap(n => [n.name?.value, n.description?.value, n.value?.value, ...(n.properties || []).filter(q => q.name === 'valuetext').map(q => q.value.value)]);
    out.push([await run('document.title'), await run('document.body.innerText'), ...ax].filter(Boolean).join('\n'));
  }
  await new Promise(r => process.stdout.write(JSON.stringify({out, errors}) + '\n', r)); await send('Browser.close').catch(() => 0); process.exit(0);
})().catch(e => { console.error(String(e)); process.exit(2); });
