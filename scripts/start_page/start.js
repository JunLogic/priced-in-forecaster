// The live river. The reader goes first: nothing of ours (numbers, words, line) is on the page until the reader compares, or asks for our forecast.
(()=>{const $=(s,r=document)=>r.querySelector(s),all=s=>[...document.querySelectorAll(s)],sig=x=>1/(1+Math.exp(-x)),lo=p=>Math.log(p/(1-p)),half=x=>Math.floor(x+.5);
const pct=p=>{const n=half(100*p);return n<1?'less than 1%':n>99?'more than 99%':n+'%'};
const walk=(s,x)=>{const k=[s];x.forEach(v=>k.push(k[k.length-1]+v));return k.map(v=>100*sig(v))};
const word=x=>{const a=Math.abs(x);return a<.05?'no effect':(a<.25?'slightly ':a<.6?'somewhat ':'strongly ')+(x>0?'Yes':'No')};
const f=v=>v.toFixed(2),ours=walk(F.start,F.steps),svgs=all('[data-seg]'),S=$('[data-start]'),P=all('[data-step]'),picks=[S,...P];
const seg=(a,b,last)=>last?`<path class="no" d="M${f(a)} 0C${f(a)} 35 ${f(a+7)} 30 ${f(a+7)} 74L107 74C107 30 100 35 100 0Z"/><path class="yes" d="M0 0L${f(a)} 0L${f(a)} 74L${f(a/2)} 100L0 74Z"/>`
 :`<path class="no" d="M100 0L${f(a)} 0C${f(a)} 50 ${f(b)} 50 ${f(b)} 100L100 100Z"/><path class="yes" d="M0 0L${f(a)} 0C${f(a)} 50 ${f(b)} 50 ${f(b)} 100L0 100Z"/>`;
const was=(a,b,last)=>last?`<path class="was" d="M${f(a)} 0L${f(a)} 74"/>`:`<path class="was" d="M${f(a)} 0C${f(a)} 50 ${f(b)} 50 ${f(b)} 100"/>`;
let shown=null,raf=0,late=0,mode='you'; // 'you': the reader's river alone; 'both': beside ours; 'ours': the reader only wants to see our forecast
const draw=(k,line)=>svgs.forEach((g,i)=>{const last=i==svgs.length-1,ends=v=>{const a=v[last?i-1:Math.max(0,i-1)];return[a,last?a:v[i],last]};g.innerHTML=k?seg(...ends(k))+(line?was(...ends(ours)):''):'<path class="wait" d="M0 0L100 0L100 100L0 100Z"/><path class="waitline" d="M20 0L20 100M40 0L40 100M60 0L60 100M80 0L80 100"/>'});
// the waiting river is drawn row by row; each row's dashes start where the row above stopped
const even=()=>{const top=svgs[0].getBoundingClientRect().top;svgs.forEach(g=>g.style.setProperty('--at',(g.getBoundingClientRect().top-top).toFixed(2)+'px'))};
const flow=(k,line)=>{cancelAnimationFrame(raf);clearTimeout(late);if(!k){shown=null;draw(null);even();return}
 const from=shown||k.map(()=>k[0]),t0=performance.now(),still=matchMedia('(prefers-reduced-motion:reduce)').matches;
 const tick=t=>{const u=still?1:Math.min(1,Math.max(0,(t-t0)/450)),e=1-(1-u)**3;shown=k.map((v,i)=>from[i]+(v-from[i])*e);draw(shown,line);if(u<1)raf=requestAnimationFrame(tick)};tick(t0);
 late=setTimeout(()=>{cancelAnimationFrame(raf);shown=k.slice();draw(shown,line)},600)};
const points=n=>`${n} point${n==1?'':'s'}`;
function go(){const both=mode==='both',mine=mode!=='ours',done=picks.filter(e=>e.value!=='').length,full=done===picks.length;
 // the same word as ours, or the same whole number, is the same answer (but "no effect" never moves the water, also where ours is a hair's breadth); a step without an answer lets the water run straight on
 const s=!mine?F.start:S.value===''?null:+S.value===half(ours[0])?F.start:lo(S.value/100),x=P.map((e,i)=>{if(!mine)return F.steps[i];const v=e.value===''||e.value==='dk'?0:+e.value;return v&&word(v)===F.words[i]?F.steps[i]:v});
 const k=s===null?null:walk(s,x),end=k&&k[k.length-1],tell=!mine||full;
 all('[data-at]').forEach(e=>{e.hidden=!tell;e.textContent=tell?pct(k[e.dataset.at]/100):''});
 all('[data-move]').forEach(e=>{e.hidden=!tell;if(!tell){e.textContent='';return}const i=+e.dataset.move,d=half(k[i])-half(k[i-1]);e.textContent=!d?'hardly any change':(d>0?'▲ up ':'▼ down ')+points(Math.abs(d))});
 all('.pick').forEach(e=>{e.hidden=!mine});picks.forEach(e=>e.classList.toggle('mine',e.value!==''));
 all('[data-said]').forEach(e=>{const i=+e.dataset.said;e.hidden=!both;e.textContent=!both?'':i?'We said '+F.words[i-1]+(P[i-1].value!=='dk'&&word(+P[i-1].value)===F.words[i-1]?', as you did.':'.'):'We start at '+pct(ours[0]/100)+'.'});
 const y=$('[data-you]');y.parentNode.hidden=!mine;y.textContent=full?pct(end/100):'?';y.classList.toggle('long',y.textContent.length>4);
 const o=$('[data-ours]');o.hidden=mode==='you';$('b',o).textContent=mode==='you'?'':pct(ours[ours.length-1]/100);
 $('[data-fault]').hidden=mode==='you'; // it says which way a report points
 document.body.classList.toggle('both',both);$('[data-compare]').hidden=both||!mine||!full;$('[data-show]').hidden=mode!=='you'||full;
 const again=$('[data-again]');again.hidden=mode==='you'&&!done;again.textContent=mine?'Start again':'Make your own forecast instead';
 let t;if(!mine)t=F.sum;else if(!full)t=done?`${done} of ${picks.length} answered. Your number appears after the last one.`:`Four short questions, then your own number.`.replace('Four',['No','One','Two','Three','Four','Five','Six','Seven'][picks.length]||picks.length);
 else if(!both)t='This is what your answers add up to.';
 else{const last=ours[ours.length-1],gaps=[{n:'where you start',d:s-F.start},...x.map((v,i)=>({n:'“'+F.names[i]+'”',d:v-F.steps[i]}))].filter(g=>Math.abs(g.d)>=.05),pts=half(end)-half(last),dir=end-last,along=gaps.filter(g=>g.d*dir>0),top=(along.length?along:[...gaps]).sort((a,b)=>Math.abs(b.d)-Math.abs(a.d))[0];
  t=!top?'You gave the same answers as we did.':(pts===0?'You end at the same number as we do. ':`You are ${points(Math.abs(pts))} ${pts>0?'higher':'lower'} than we are. `)+(pts===0&&gaps.length>1?'Your other answers cancel out.':gaps.length>1?`What separates us most is ${top.n}.`:`What separates us is ${top.n}.`)+' The dashed line is our river.'}
 $('[data-gap]').textContent=t;flow(k,both&&k.some((v,i)=>Math.abs(v-ours[i])>.01))}
document.body.classList.add('on');addEventListener('resize',even);addEventListener('load',even);picks.forEach(e=>{e.value='';e.addEventListener('change',go)});
const to=(m,clear)=>()=>{mode=m;if(clear)picks.forEach(e=>{e.value=''});go();if(m==='you')S.focus()};
$('[data-compare]').addEventListener('click',to('both'));$('[data-show]').addEventListener('click',to('ours'));$('[data-again]').addEventListener('click',to('you',true));go()})();
