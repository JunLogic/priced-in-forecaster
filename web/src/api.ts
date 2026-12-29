export interface Row {
  market_id: string; venue: string; title: string; url: string; rules: string; relation: string
  role: 'used'|'considered'|'excluded'; price: number|null; bid: number|null; ask: number|null
  volume: number|null; last_trade_at: string|null; stale: boolean; original_price: number|null
  overridden: boolean; sensitivity: number; rule_match: string; note: string
}
export interface Candidate {
  id: string; family: string; valid: boolean; why: string; p: number|null
  meta: { dim?: string; survival?: boolean; direction?: string; extrapolated?: boolean; field?: string[] }
}
export interface Answer {
  id: string; question: {raw:string}; case:string; p:number|null; range:[number,number]|null
  spread?:[number,number]|null
  reconstruction_padding?:number
  bounds:[number,number]|null; how:string; warnings:string[]; scenario:boolean
  inputs:Row[]; assumptions:{name:string; value:number; min:number; max:number; step:number; description:string}[]
  candidates:Candidate[]; selected:string|null; nearest:{market_id:string; title:string; price:number|null}[]
  provenance:{hidden:string[];mode:string; as_of:string; store:string; store_hash:string; commit:string; prompt_version:string; seed:number; llm_model:string}
}
export type Op = {op:'set_price'; market_id:string; value:number} | {op:'exclude'|'include'; market_id:string}
  | {op:'set_assumption'; name:string; value:number} | {op:'select_candidate'; id:string}
export type Patch = {ops:Op[]}
export interface Scenario {id:string; answer:Answer; current:Answer; patches:Patch[]}
export interface Status {mode:string; ollama_up:boolean; model_present:boolean; llm_model:string; offline:boolean; demo_snapshot:string|null; stores:{live:{last_synced?:number}}}
export const percent = (p:number|null) => p == null ? '—' : (100*p).toFixed(1)+'%'
export const SPREAD_LABEL = 'Input and model spread'
export const BAND_LABEL = '90% band (dev-fitted)'
export type RangeLine = {label:string; text:string; primary:boolean; note:string}
// The primary range is the raw input and model spread. When the answer carries dev-fitted padding, its
// `range` is the padded band and is shown on its own line. Older bundles have `range` only.
export function rangeLines(answer:Answer):RangeLine[] {
  const band = !!answer.reconstruction_padding && answer.candidates.find(c=>c.id===answer.selected)?.family!=='prior'
  const span = (r:[number,number]) => r.map(percent).join(' – ')
  const spread = answer.spread ?? (band ? null : answer.range)
  const lines:RangeLine[] = []
  if (spread) lines.push({label:SPREAD_LABEL, text:span(spread), primary:true,
    note:'Selected and other valid models with each input moved across its quoted or proxy spread. Not a calibrated interval.'})
  if (band && answer.range) lines.push({label:BAND_LABEL, text:span(answer.range), primary:!spread,
    note:`The spread widened by ±${(100*(answer.reconstruction_padding ?? 0)).toFixed(1)} pp, fitted to 90% coverage of hidden prices on dev reconstructions.`})
  return lines
}
export async function api<T>(path:string, body?:unknown):Promise<T> {
  const r = await fetch('/api/'+path, body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  if (!r.ok) {
    const error = await r.json().catch(()=>({}))
    throw new Error(typeof error.detail==='string'?error.detail:`Request failed (${r.status})`)
  }
  return r.json()
}
export function download(name:string, content:string, type:string) {
  const url = URL.createObjectURL(new Blob([content],{type}))
  const a=document.createElement('a')
  a.href=url
  a.download=name
  a.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
