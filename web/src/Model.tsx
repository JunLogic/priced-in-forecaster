import { useEffect, useState } from 'react'
import { CartesianGrid, ComposedChart, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from 'recharts'
import { api, percent, type Answer, type Op } from './api'

type Point = {x:number; quote:number|null; fit:number; target:number|null}
function Ladder({answer,date}:{answer:Answer;date:boolean}) {
  const [points,setPoints]=useState<Point[]>([])
  const [error,setError]=useState('')
  useEffect(()=>{
    let active=true
    setPoints([])
    setError('')
    api<Point[]>('answers/'+answer.id+'/curve').then(p=>{if(active)setPoints(p)}).catch(e=>{if(active)setError(e.message)})
    return ()=>{active=false}
  },[answer.id])
  const axis=(x:number)=>date?new Date(x*1000).toISOString().slice(0,10):x.toLocaleString()
  return <>{error && <p role="alert">{error}</p>}<ResponsiveContainer width="100%" height={245}>
    <ComposedChart data={points} margin={{left:0,right:20,top:12,bottom:5}}>
      <CartesianGrid stroke="#d5ddd6" vertical={false}/><XAxis type="number" dataKey="x" domain={['dataMin','dataMax']} tickFormatter={axis} tickCount={4}/>
      <YAxis width={48} tickFormatter={percent}/><Tooltip labelFormatter={(x)=>axis(Number(x))} formatter={(v)=>percent(Number(v))}/>
      <Line name="Fitted probability" dataKey="fit" stroke="#215b48" strokeWidth={2.5} dot={false} isAnimationActive={false}/>
      <Scatter name="Quoted rung" dataKey="quote" fill="#266b52" isAnimationActive={false}/>
      <Scatter name="Answer" dataKey="target" fill="#d07228" shape="diamond" isAnimationActive={false}/>
    </ComposedChart></ResponsiveContainer></>
}
export function Model({a,edit}:{a:Answer;edit:(op:Op)=>void}) {
  const c=a.candidates.find(c=>c.id===a.selected && c.valid)
  return <section><h2>Model</h2>
    {c && <><h3>{c.family}</h3><p>{c.why}</p></>}
    {c?.family==='ladder' && <><small>{c.meta.dim==='date'?(c.meta.survival?'Survival':'Occurrence'):c.meta.direction||'Inferred direction'} · {c.meta.extrapolated?'Extrapolated':'Interpolated'} · points show quoted rungs · diamond marks answer</small><Ladder answer={a} date={c.meta.dim==='date'}/></>}
    {c?.family==='partition' && <div className="bars">{a.inputs.filter(r=>c.meta.field?.includes(r.market_id)&&r.role!=='excluded').map(r=><div key={r.market_id}><span>{r.title}</span><meter min={0} max={1} value={r.price||0}/><b>{percent(r.price)}</b></div>)}<p>Selected field estimate <b>{percent(a.p)}</b></p></div>}
    {a.bounds && <><p>{c?.family==='logic'?'Fréchet bounds':'Deadline monotonicity bounds'} <b>{a.bounds.map(percent).join(' – ')}</b></p><div className="bounds"><i style={{left:percent(a.bounds[0]),width:percent(a.bounds[1]-a.bounds[0])}}/><em style={{left:percent(a.p)}}/></div></>}
    {c?.family==='copy' && <div className="pair"><p><b>Question</b><br/>{a.question.raw}</p>{a.inputs.filter(r=>r.role==='used').map(r=><p key={r.market_id}><b>Market rules · {r.rule_match}</b><br/>{r.rules||r.note||'Resolution text unavailable'}</p>)}</div>}
    {a.assumptions.map(k=><label className="knob" key={k.name}><b>{k.name.replaceAll('_',' ')} · {k.value}</b><small>{k.description}</small>
      <input aria-label={k.name} type="range" min={k.min} max={k.max} step={k.step} key={a.id} defaultValue={k.value}
      onPointerUp={e=>{if(+e.currentTarget.value!==k.value)edit({op:'set_assumption',name:k.name,value:+e.currentTarget.value})}}
      onKeyUp={e=>{if(+e.currentTarget.value!==k.value)edit({op:'set_assumption',name:k.name,value:+e.currentTarget.value})}}/></label>)}
    {a.candidates.length>0 && <label>Candidate model<select value={a.selected||''} onChange={e=>edit({op:'select_candidate',id:e.target.value})}>{a.candidates.map(c=><option key={c.id} disabled={!c.valid} value={c.id}>{c.id} · {percent(c.p)}</option>)}</select></label>}
    {!c && <p>No structural model is available.</p>}
  </section>
}
