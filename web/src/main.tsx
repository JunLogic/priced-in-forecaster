import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { api, download, percent, rangeLines, type Answer, type Op, type Patch, type Scenario, type Status } from './api'
import { Model } from './Model'
import { Inputs } from './Inputs'
import { Evidence, Reconstruct } from './Workbench'
import './style.css'

type Example = {type:string; question:string; date:string}
const defaultExamples:Example[]=[
  {type:'Deadline',question:'Will there be a Russia x Ukraine ceasefire agreement by March 15, 2027?',date:'2026-10-15'},
  {type:'Field',question:'Will someone other than Benjamin Netanyahu and Gadi Eizenkot be the next Prime Minister of Israel?',date:'2026-10-15'},
  {type:'Joint event',question:'Will both a Russia x Ukraine ceasefire agreement and a US recession happen by December 31, 2026?',date:'2026-10-15'},
  {type:'No basis',question:'Will a human land on Mars by 2030?',date:'2026-10-15'}
]
function report(a:Answer){
  return ['# '+a.question.raw,'',a.case+(a.scenario?' · Scenario':''),percent(a.p),
    ...(rangeLines(a).length?rangeLines(a).map(l=>`${l.label} · ${l.text}`):['Range · —']),a.how,...a.warnings,'','## Inputs',
    ...a.inputs.map(r=>`- [${r.title}](${r.url}) · ${r.role} · ${percent(r.price)} · original ${percent(r.original_price)}`),
    '','## Assumptions',...a.assumptions.map(k=>`- ${k.name} = ${k.value} · ${k.description}`),
    '','Selected model '+a.selected,'','## Provenance',JSON.stringify(a.provenance,null,2)].join('\n')
}
function App(){
  const [panel,setPanel]=useState('Calculator')
  const [examples,setExamples]=useState(defaultExamples)
  const [status,setStatus]=useState<Status>()
  const [question,setQuestion]=useState('')
  const [date,setDate]=useState('2026-10-15')
  const [live,setLive]=useState(false)
  const [venues,setVenues]=useState(['polymarket','kalshi'])
  const [busy,setBusy]=useState('')
  const [error,setError]=useState('')
  const [history,setHistory]=useState<Answer[]>([])
  const [patches,setPatches]=useState<Patch[]>([])
  const [index,setIndex]=useState(0)
  const [saved,setSaved]=useState<{id:string;question:string}[]>([])
  const [selectedSave,setSelectedSave]=useState('')
  const a=history[index]
  const original=history[0]
  const refresh=async()=>setStatus(await api<Status>('status'))
  const list=async()=>setSaved((await api<{scenarios:typeof saved}>('scenarios')).scenarios)
  useEffect(()=>{Promise.all([refresh(),list(),api<Example[]>('examples').then(items=>{if(items.length)setExamples(items)})]).catch(e=>setError(e.message))},[])
  async function run(label:string,fn:()=>Promise<void>){
    setBusy(label)
    setError('')
    try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy('')}
  }
  function show(answer:Answer){
    setHistory([answer])
    setIndex(0)
    setPatches([])
  }
  function ask(){
    run('Finding markets',async()=>{
      const reply=await api<Answer>('ask',{question,as_of:live?null:date,venues:venues.length===2?null:venues})
      show(reply)
    })
  }
  function edit(op:Op){
    run('Updating scenario',async()=>{
      const patch={ops:[op]}
      const next=await api<Answer>('recompute',{answer_id:a.id,patch})
      setHistory([...history.slice(0,index+1),next])
      setPatches([...patches.slice(0,index),patch])
      setIndex(index+1)
    })
  }
  function save(){
    run('Saving scenario',async()=>{
      const sc=await api<Scenario>('scenarios',{scenario:{answer:original,current:a,patches:patches.slice(0,index)}})
      await list()
      setSelectedSave(sc.id)
    })
  }
  function load(){
    run('Loading scenario',async()=>{
      const sc=await api<Scenario>('scenarios/'+selectedSave)
      const steps=[sc.answer]
      for(const patch of sc.patches.slice(0,-1)){
        steps.push(await api<Answer>('recompute',{answer_id:steps[steps.length-1].id,patch}))
      }
      if(sc.current.id!==sc.answer.id)steps.push(sc.current)
      setHistory(steps)
      setIndex(steps.length-1)
      setPatches(sc.patches)
      setQuestion(sc.answer.question.raw)
      setLive(sc.answer.provenance.mode==='live')
      setDate(sc.answer.provenance.as_of.slice(0,10))
    })
  }
  return <><header><div className="mast"><strong>implied<span>.</span></strong><small>Market calculator</small></div>
    <span>{status?.demo_snapshot?'Demo snapshot · '+status.demo_snapshot.slice(0,10):'Local workspace'}</span></header>
    <main><nav aria-label="Workspace">{['Calculator','Reconstruct','Evidence'].map(name=><button key={name} aria-pressed={panel===name} onClick={()=>setPanel(name)}>{name}</button>)}</nav>
    {panel==='Evidence'?<Evidence/>:panel==='Reconstruct'?<Reconstruct/>:<fieldset disabled={!!busy}><section className="ask"><h1>Ask the market</h1>
      <form onSubmit={e=>{e.preventDefault();ask()}}><div className="query"><input aria-label="Question" required minLength={3} maxLength={500} placeholder="What probability do these markets imply?" value={question} onChange={e=>setQuestion(e.target.value)}/><button className="primary" disabled={!venues.length}>Ask ↗</button></div>
      <div className="filters"><label>Data <select value={live?'live':'as_of'} onChange={e=>setLive(e.target.value==='live')}><option value="as_of">As-of date</option><option value="live">{status?.demo_snapshot?'Frozen snapshot':'Live'}</option></select></label>
      {!live && <input aria-label="As-of date (UTC)" required type="date" value={date} onChange={e=>setDate(e.target.value)}/>}
      {['polymarket','kalshi'].map(v=><label key={v}><input type="checkbox" checked={venues.includes(v)} onChange={e=>setVenues(e.target.checked?[...venues,v]:venues.filter(x=>x!==v))}/>{v}</label>)}</div></form>
      <div className="chips">{examples.map(ex=><button key={ex.question} title={ex.question} onClick={()=>{setQuestion(ex.question);setLive(!ex.date);setDate(ex.date)}}>{ex.type}{ex.type.startsWith('T')?' · '+ex.question.slice(0,42)+(ex.question.length>42?'…':''):''}</button>)}</div>
    </section>
    {busy && <p role="status">{busy}…</p>}{error && <p role="alert">{error}</p>}
    {a && <><article className="answer"><div className="eyebrow">{a.case.replace('_',' ')}{a.scenario?' · Scenario':''}</div><h2>{a.question.raw}</h2><div className="number">{a.p==null?'No basis':percent(a.p)}</div>
      {rangeLines(a).map(l=><p key={l.label} title={l.note}>{l.primary?<b>{l.text}</b>:l.text} · {l.label}</p>)}<p>{a.how}</p>
      {a.warnings.map(w=><div className="warning" key={w}>{w}</div>)}
      <small>As of {a.provenance.as_of} · {a.provenance.store} · {a.provenance.llm_model}</small>
      <details><summary>Provenance</summary><pre>{JSON.stringify(a.provenance,null,2)}</pre></details>
      {a.nearest.length>0&&<details><summary>Nearest markets</summary>{a.nearest.map(n=><p key={n.market_id}>{n.title} · {percent(n.price)}</p>)}</details>}
    </article>{a.case==='no_basis' && <section><form className="actions" onSubmit={e=>{e.preventDefault()
      const field=e.currentTarget.elements.namedItem('prior') as HTMLInputElement
      edit({op:'set_assumption',name:'prior',value:field.valueAsNumber/100})}}>
      <label>Personal scenario prior (%) <input name="prior" type="number" min={0} max={100} step="any" required/></label><button>Apply prior</button></form></section>}
    <Model a={a} edit={edit}/><Inputs key={a.id} rows={a.inputs} edit={edit}/>
    <section><h2>Compare scenarios</h2><p>Original <b>{percent(original.p)}</b> · Current <b>{percent(a.p)}</b></p>
      <div className="actions"><button disabled={!index} onClick={()=>setIndex(index-1)}>Undo</button><button disabled={index+1===history.length} onClick={()=>setIndex(index+1)}>Redo</button>
      <button onClick={save}>Save scenario</button><button onClick={()=>download('implied-report.md',report(a),'text/markdown')}>Export report</button></div>
    </section></>}
    <section><h2>Saved scenarios</h2>{saved.length?<div className="actions"><select aria-label="Saved scenarios" value={selectedSave} onChange={e=>setSelectedSave(e.target.value)}><option value="">Select scenario</option>{saved.map(s=><option key={s.id} value={s.id}>{s.question} · {s.id.slice(0,6)}</option>)}</select><button disabled={!selectedSave} onClick={load}>Load scenario</button></div>:<p>No saved scenarios yet.</p>}</section>
    <section><label>What if…<input disabled placeholder="Plain-English edits are not enabled yet"/></label></section>
    <footer><span>{status?`Ollama ${status.ollama_up?'up':'down'} · ${status.llm_model} · ${status.model_present?'installed':'unavailable'}`:'Checking local services…'}</span>
    <span>Last sync {status?.stores.live.last_synced?new Date(status.stores.live.last_synced*1000).toISOString():'unavailable'}</span>
    <button disabled={status?.offline} onClick={()=>run('Syncing markets',async()=>{const r=await api<{ok:boolean;error:string}>('sync',{});if(!r.ok)throw Error(r.error);await refresh()})}>Sync</button></footer>
    </fieldset>}</main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
