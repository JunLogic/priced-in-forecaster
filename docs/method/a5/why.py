"""Where the error of the 15 finished A5 pairs comes from: starting point or steps? Stored files only, no new forecast.

    python docs/method/a5/why.py [<folder of the bank a5-20261223b>]

Written AFTER the scores were known, on questions that are used up. It can suggest a fix and can never prove one.
KL and Brier are distances to the hidden Kalshi price. s = starting point, move = everything after it, in log-odds.
"""
import sys
import json,math,os,statistics as st
J=json.load(open('docs/method/a5/score.json',encoding='utf-8')); S=J['raw']['rows']; B=(sys.argv[1].rstrip('/\\')+'/') if len(sys.argv)>1 else 'runs/harness/bench/a5-20261223b/'
L=lambda p: json.load(open(p,encoding='utf-8')) if os.path.exists(p) else {}
lg=lambda p: math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99))); ex=lambda x:1/(1+math.exp(-x))
kl=lambda c,q: (lambda c,q: c*math.log(c/q)+(1-c)*math.log((1-c)/(1-q)))(min(max(c,.01),.99),min(max(q,.01),.99))
odds={x for f in J['flags'].values() for x in f.get('odds_pattern',[])}
R=[]
for t,a in S['V4+M'].items():
    if a['q'] is None: continue
    b=S['S+M'][t]; c=a['crowd']; pk=L(B+f'V4pM/{t}/pack.json'); s3=L(B+f'SpM/{t}/record.json')['base_rate']['p0']
    single=pk['structure']=='single'; s4=pk['parts'][0]['start']['p'] if single else None
    R.append(dict(t=t,c=c,q3=b['q'],q4=a['q'],s3=s3,s4=s4,single=single,odds=t in odds,both=a['valid'] and b['valid'],n=pk['parts'][0]['start'].get('n'),kind=pk['parts'][0]['start']['kind']))
print('%-24s %5s | %5s %5s %6s %5s | %5s %5s %6s %5s | need3 need4'%('q','price','s3','q3','move3','kl3','s4','q4','move4','kl4'))
for r in R:
    c=r['c']; m3=lg(r['q3'])-lg(r['s3']); m4=lg(r['q4'])-lg(r['s4']) if r['single'] else float('nan')
    r['m3'],r['m4']=m3,m4
    print('%-24s %5.2f | %5.2f %5.2f %+6.2f %5.3f | %5.2f %5.2f %+6.2f %5.3f | %+5.2f %+5.2f %s %s %s'%(r['t'][:24],c,r['s3'],r['q3'],m3,kl(c,r['q3']),r['s4'] or -1,r['q4'],m4,kl(c,r['q4']),lg(c)-lg(r['s3']),(lg(c)-lg(r['s4'])) if r['single'] else float('nan'),r['kind'],'ODDS' if r['odds'] else '','' if r['both'] else 'one not valid'))
for name,sel in (('single, no odds flag',[r for r in R if r['single'] and not r['odds']]),('single, no odds flag, both valid',[r for r in R if r['single'] and not r['odds'] and r['both']])):
    f=lambda g: st.mean(kl(r['c'],ex(g(r))) for r in sel)
    print('\n',name,len(sel)); 
    print(' starts alone: v3 %.3f  v4 %.3f'%(f(lambda r:lg(r['s3'])),f(lambda r:lg(r['s4']))))
    print(' as run:       v3 %.3f  v4 %.3f'%(f(lambda r:lg(r['q3'])),f(lambda r:lg(r['q4']))))
    print(' v4 start + v3 moves %.3f | v3 start + v4 moves %.3f'%(f(lambda r:lg(r['s4'])+r['m3']),f(lambda r:lg(r['s3'])+r['m4'])))
    print(' v4 moves x k:',{k:round(f(lambda r:lg(r['s4'])+k*r['m4']),3) for k in (.5,.75,1,1.25,1.5,2,2.5)})
    print(' v3 moves x k:',{k:round(f(lambda r:lg(r['s3'])+k*r['m3']),3) for k in (.5,.75,1,1.25,1.5,2)})
    print(' mean |move| v3 %.2f v4 %.2f'%(st.mean(abs(r['m3']) for r in sel),st.mean(abs(r['m4']) for r in sel)))
    print(' half-half start, v4 moves %.3f; average of the two forecasts %.3f'%(f(lambda r:(lg(r['s3'])+lg(r['s4']))/2+r['m4']),f(lambda r:(lg(r['q3'])+lg(r['q4']))/2)))
    d=sorted(((kl(r['c'],r['q4'])-kl(r['c'],r['q3']),r['t']) for r in sel),reverse=True); print(' loss by question',[(round(x,3),t[:16]) for x,t in d])
print('\n--- pulling a small count towards the broad rate: p = (n*own + m*broad)/(n+m), "history" and "same_kind" starts only')
for name,sel in (('9 (one side may be invalid)',[r for r in R if r['single'] and not r['odds']]),('8 both valid',[r for r in R if r['single'] and not r['odds'] and r['both']]),('11 with odds-flagged',[r for r in R if r['single'] and r['both']])):
    def s(r,m):
        n=r['n']
        return r['s4'] if r['kind']=='category' or not n else (n*r['s4']+m*r['s3'])/(n+m)
    print(name,{m:(round(st.mean(kl(r['c'],s(r,m)) for r in sel),3),round(st.mean(kl(r['c'],ex(lg(s(r,m))+r['m4'])) for r in sel),3)) for m in (0,3,5,10,20,50)},'(start alone, with v4 moves)')
r=next(r for r in R if 'EFTA' in r['t'])
sel=[r for r in R if r['single'] and not r['odds'] and 'EFTA' not in r['t']]
print('without EFTA2:',{m:round(st.mean(kl(r['c'],ex(lg((r['n']*r['s4']+m*r['s3'])/(r['n']+m) if r['kind']!='category' and r['n'] else r['s4'])+r['m4'])) for r in sel),3) for m in (0,5,10,20)}, 'v3 there',round(st.mean(kl(r['c'],r['q3']) for r in sel),3))
print('starts nearer the price than the broad rate:',[(r['t'][:14],r['kind'],round(abs(lg(r['c'])-lg(r['s3']))-abs(lg(r['c'])-lg(r['s4'])),2)) for r in R if r['single']])
