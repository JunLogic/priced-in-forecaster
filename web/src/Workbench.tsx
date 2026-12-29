import { useEffect, useState } from 'react'
import { api, percent, rangeLines, BAND_LABEL, SPREAD_LABEL, type Answer } from './api'

type EvidenceRow={id:string;split:string;label?:string;arm?:string;version:string;llm:string;n:number;events:number;
  coverage:number|null;window:string[];reconstruction_padding?:number;
  range_calibration?:{inside:number|null;n:number}|null;vs:Record<string,{mean:number|null;lo:number|null;hi:number|null}>}
const evidenceDate = new Intl.DateTimeFormat('en-GB', {day:'numeric', month:'short', year:'numeric', timeZone:'UTC'})
function evidenceWindow(row:EvidenceRow) {
  const dates=row.window.map(day=>new Date(day))
  return dates.length===2 && dates.every(day=>Number.isFinite(day.getTime()))
    ? evidenceDate.formatRange(dates[0], dates[1]).replace(/\s*–\s*/g, '–') : row.window.join(' to ')
}
export function Evidence(){
  const [rows,setRows]=useState<EvidenceRow[]>()
  const [error,setError]=useState('')
  useEffect(()=>{api<EvidenceRow[]>('evidence').then(setRows).catch(e=>setError(e.message))},[])
  return <section><h1>Evidence</h1><p>Implemented · reconstruction smoke-tested. Each comparison hides a market and its near-duplicates, then compares the estimate with the hidden price on the same date.</p>
    {error && <p role="alert">{error}</p>}{!rows && !error && <p>Loading results…</p>}{rows?.length===0 && <p>No recorded results.</p>}
    {rows?.map(r=><article key={r.id}><h2>{r.label ?? (r.split==='dev'?'Dev (tuning data, in-sample)':'Held-out test')}</h2>
      <p>{r.arm && `${r.arm} · `}{evidenceWindow(r)} · {r.llm==='none'?'No LLM':r.llm} · {r.n} market-days across {r.events} events</p>
      {r.n===0?<p>No eligible market-days.</p>:<p>{percent(r.coverage)} answered</p>}
      {r.range_calibration?.inside!=null && <p>{percent(r.range_calibration.inside)} of hidden prices inside the
        {' '+(r.reconstruction_padding?BAND_LABEL:SPREAD_LABEL.toLowerCase())} (n={r.range_calibration.n})</p>}
      {r.n>0 &&
      <div className="scroll"><table><thead><tr><th>Baseline</th><th>Mean KL loss difference¹</th><th>95% CI</th><th>Answer coverage</th></tr></thead>
      <tbody>{Object.entries(r.vs).map(([key,v])=><tr key={key}><td>{key}</td><td>{v.mean?.toFixed(3) ?? '—'}</td>
        <td>{v.lo!=null && v.hi!=null?`${v.lo.toFixed(3)} to ${v.hi.toFixed(3)}`:'—'}</td>
        <td>{percent(r.coverage)}</td></tr>)}</tbody></table></div>}</article>)}
    <small>¹ Baseline loss minus calculator loss across all questions. Abstentions receive the nearest-market baseline loss. Confidence intervals use a paired bootstrap clustered by event.</small>
  </section>
}
export function Reconstruct(){
  const [date,setDate]=useState('2026-10-15')
  const [query,setQuery]=useState('')
  const [hits,setHits]=useState<{market_id:string;title:string}[]>()
  const [seed,setSeed]=useState(0)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [result,setResult]=useState<{answer:Answer;price:number;market_id:string}>()
  async function run(fn:()=>Promise<void>){
    setBusy(true);setError('')
    try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}
  }
  function reconstruct(mid?:string){
    run(async()=>{
      const r=await api<NonNullable<typeof result>>('reconstruct',mid?{market_id:mid,as_of:date}:{seed})
      setResult(r)
      if(!mid)setSeed(seed+1)
    })
  }
  return <section><h1>Reconstruct a market</h1><p>Hide a historical market and its near-duplicates. Estimate its price from the markets visible on that date.</p>
    <fieldset disabled={busy}><form className="filters" onSubmit={e=>{e.preventDefault();run(async()=>{
      const found=await api<{hits:typeof hits}>('markets/search?'+new URLSearchParams({q:query,as_of:date,k:'15'}))
      setHits(found.hits)
    })}}><input type="date" required aria-label="Reconstruction date" value={date} onChange={e=>{setDate(e.target.value);setHits(undefined)}}/>
    <input required minLength={2} placeholder="Find a market" aria-label="Find a market" value={query} onChange={e=>setQuery(e.target.value)}/><button>Search</button>
    <button type="button" onClick={()=>reconstruct()}>Random market</button></form>
    {hits && <div className="chips">{!hits.length?'No matching markets.':hits.map(h=><button key={h.market_id} onClick={()=>reconstruct(h.market_id)}>{h.title}</button>)}</div>}</fieldset>
    {busy && <p role="status">Reading historical markets…</p>}{error && <p role="alert">{error}</p>}
    {result && <article className="answer"><small>As of {result.answer.provenance.as_of} · {result.answer.provenance.hidden?.length} masked</small>
      <h2>{result.answer.question.raw}</h2><div className="pair"><p>Reconstruction <b>{result.answer.p===null?'No basis':percent(result.answer.p)}</b></p><p>Hidden price <b>{percent(result.price)}</b></p></div>
      {rangeLines(result.answer).map(l=><p key={l.label} title={l.note}>{l.label} · {l.primary?<b>{l.text}</b>:l.text}</p>)}<p>{result.answer.how}</p>
      {result.answer.warnings.map(w=><p key={w}>{w}</p>)}<h3>Visible inputs</h3>
      {result.answer.inputs.length===0 && <p>No related inputs.</p>}
      {result.answer.inputs.map(r=><p key={r.market_id}><a href={r.url} target="_blank" rel="noreferrer">{r.title}</a> · {percent(r.price)} · {r.role}</p>)}</article>}
  </section>
}
