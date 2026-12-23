"""Test B scores and the pre-registered verdicts. python lab/analyse2.py <stage> <judge> <strong|partial>"""
import sys, json, collections, numpy as np
from data import ROOT; from topics import load
import judge2, analyse as A
ARMS=A.ARMS; PAIRS=[('SKILL','TVA'),('SKILL','HYBRID'),('HYBRID','TVA'),('TVA','RANDOM'),('SKILL','PLAIN'),('SKILL','CLOSED'),('PLAIN','CLOSED')]
def rows(stage,jt,partial):
    J=json.loads((ROOT/f'results/judged2_{stage}_{jt}.json').read_text()); date={m['id']:m['date'] for m in load()}; out=[]
    for r in J:
        o=judge2.outcome(r,partial); late=lambda v:[[i,g] for i,g in v if g!='later' or date[i]>='2026-08-01']
        o['hit_aug']=judge2.outcome(dict(strong=late(r['strong']),partial=late(r['partial'])),partial)['hit']
        o['n_strong']=len(r['strong']); o['ids']=[i for i,_ in r['strong']]; out.append({**{k:r[k] for k in('arm','topic','seed','rank','src','text')},**o})
    return out
def controls(R):
    c=collections.defaultdict(list)
    for r in R:
        if r['arm'] in('ctl_future','ctl_corpus'): c[r['arm']].append(r['src'] in r['ids'])
        elif r['arm']=='ctl_foreign': c[r['arm']].append(r['n_strong']>0)
    return {k:[int(sum(v)),len(v)] for k,v in c.items()}
def missing(stage,X):
    want=json.loads((ROOT/'lab/../results/expected_runs.json').read_text())[stage] if (ROOT/'results/expected_runs.json').exists() else None
    got=collections.Counter((r['arm'],r['topic']) for r in X if r['rank']==1)
    return {a:int(sum(v for (b,_),v in got.items() if b==a)) for a in ARMS}
def main(stage,jt,mode):
    R=rows(stage,jt,mode=='partial'); X=[r for r in R if not r['arm'].startswith('ctl')]; out=dict(mode=mode,controls=controls(R),runs=missing(stage,X),candidates=collections.Counter(r['arm'] for r in X))
    print('controls',out['controls'],'\nruns per arm',out['runs'])
    for key in ('hit','void_hit','hit_strong','hit_aug','covered','known','partly_covered','n_strong'):
        ts,M=A.table(X,key); mu=np.nanmean(M,0); out[key]=dict(topics=len(ts))
        print(f'\n{key}  ({len(ts)} topics, mean per candidate, 95% range over topics)')
        for j,a in enumerate(ARMS): lo,hi=A.boot(M,lambda m:np.nanmean(m[:,j])); out[key][a]=[float(mu[j]),float(lo),float(hi)]; print(f'  {a:7s} {mu[j]:.3f}  [{lo:.3f}, {hi:.3f}]')
        for a,b in PAIRS:
            i,k=ARMS.index(a),ARMS.index(b); n=int((~np.isnan(M[:,i])&~np.isnan(M[:,k])).sum()); d,(lo,hi)=A.diff(M,a,b); v,m=A.verdict(d,lo,hi,mu[k]); out[key][f'{a}-{b}']=[float(d),float(lo),float(hi),v,float(m),n]
            print(f'  {a}-{b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] on {n} topics'+(f'  -> {v} (margin {m:.3f})' if key in('hit','hit_aug') else ''))
    # first-ranked candidate and hits per run
    ts,M=A.table([r for r in X if r['rank']==1],'hit'); out['hit_rank1']={a:float(np.nanmean(M[:,j])) for j,a in enumerate(ARMS)}; print('\nhit rate of rank-1 candidates',{a:round(v,3) for a,v in out['hit_rank1'].items()})
    L=[json.loads(l) for l in open(ROOT/'runs/ledger.jsonl')]; usd=collections.defaultdict(float)
    for l in L:
        p=l['key'].split('/')
        if p[0]==stage: usd[p[1]]+=l['usd']
    hits=collections.Counter(r['arm'] for r in X if r['hit']); out['usd_per_hit']={a:(usd[a]/hits[a] if hits[a] else None) for a in ARMS}; out['gen_usd']=dict(usd); print('generation USD',{a:round(usd[a],2) for a in ARMS},'\nUSD per hit',{a:(round(v,2) if v else None) for a,v in out['usd_per_hit'].items()})
    (ROOT/f'results/analysis2_{stage}_{jt}_{mode}.json').write_text(json.dumps(out,indent=1,default=int)); return out
if __name__=='__main__': main(*sys.argv[1:4])
