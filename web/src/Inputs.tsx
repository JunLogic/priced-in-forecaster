import { percent, type Row, type Op } from './api'

export function Inputs({rows,edit}:{rows:Row[];edit:(op:Op)=>void}) {
  if(!rows.length)return null
  return <section><h2>Market inputs <small>{rows.length}</small></h2><div className="scroll"><table>
    <thead><tr>{['Include','Source market','Relation','Price (%)','Bid / ask','Volume','Last trade (UTC)','Sensitivity'].map(h=><th key={h}>{h}</th>)}</tr></thead>
    <tbody>{rows.map(r=><tr key={r.market_id}>
      <td><input type="checkbox" aria-label={'Include '+r.title} checked={r.role!=='excluded'} onChange={e=>edit({op:e.target.checked?'include':'exclude',market_id:r.market_id})}/></td>
      <td><small>{r.venue} · {r.role}</small><a href={r.url||undefined} target="_blank" rel="noreferrer">{r.title}</a></td>
      <td title={r.note}>{r.relation.replaceAll('_',' ')}</td>
      <td><input type="number" min="0" max="100" step="any" aria-label={'Price for '+r.title} defaultValue={r.price==null?'':Number((100*r.price).toFixed(4))}
        className={r.overridden?'edited':''} title={'Original '+percent(r.original_price)}
        onKeyDown={e=>{if(e.key==='Enter')e.currentTarget.blur()}}
        onBlur={e=>{const n=e.currentTarget.valueAsNumber
          if(e.currentTarget.reportValidity() && Number.isFinite(n) && n/100!==r.price)edit({op:'set_price',market_id:r.market_id,value:n/100})
        }}/></td>
      <td>{percent(r.bid)} / {percent(r.ask)}</td><td>{r.volume?.toLocaleString()??'—'}</td>
      <td>{r.last_trade_at?.slice(0,16).replace('T',' ')||'—'} {r.stale&&<b>Stale</b>}</td>
      <td><meter aria-label="Absolute sensitivity" min={0} max={Math.max(1,...rows.map(r=>Math.abs(r.sensitivity)))} value={Math.abs(r.sensitivity)}/>{r.sensitivity.toFixed(2)}</td>
    </tr>)}</tbody></table></div></section>
}
