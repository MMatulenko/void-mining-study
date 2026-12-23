"""Scores and the pre-registered verdict. python lab/analyse.py <stage> <judge>"""
import sys, json, numpy as np, collections
from data import ROOT
ARMS=['SKILL','TVA','HYBRID','PLAIN','RANDOM','CLOSED']; B=10000
def rows(stage,jt):
    J=json.loads((ROOT/f'results/judged_{stage}_{jt}.json').read_text()); f=ROOT/f'results/second_{stage}_{jt}.json'; S={(r['topic'],r['arm'],r['seed'],r['rank']):r['second'] for r in (json.loads(f.read_text()) if f.exists() else [])}; out=[]
    for r in J:
        g={x for _,x in r['strong']}; s=S.get((r['topic'],r['arm'],r['seed'],r['rank'])) if not r['arm'].startswith('ctl') else None
        o=dict(arm=r['arm'],topic=r['topic'],seed=r['seed'],rank=r['rank'],src=r.get('src'),ids=[i for i,_ in r['strong']],n_strong=len(r['strong']),covered='corpus' in g or bool(s and s['corpus']),first_hit='future' in g and 'corpus' not in g,unchecked=bool(g&{'future','held'}) and 'corpus' not in g and s is None)
        o['new_corpus']=bool(s and s['future'] and not s['corpus']); o['new_field']=o['new_corpus'] and not s['rest'] and not s['held'] and 'held' not in g; o['held']=bool(s and s['held'] and not s['corpus']); out.append(o)
    return out
def controls(R):
    c=collections.defaultdict(list)
    for r in R:
        if r['arm'] in('ctl_future','ctl_corpus'): c[r['arm']].append(r['src'] in r['ids'])
        if r['arm']=='ctl_foreign': c[r['arm']].append(r['n_strong']>0)
    return {k:(sum(v),len(v)) for k,v in c.items()}
def table(R,key):
    """topic x arm mean per candidate"""
    ts=sorted({r['topic'] for r in R}); M=np.full((len(ts),len(ARMS)),np.nan)
    for i,t in enumerate(ts):
        for j,a in enumerate(ARMS):
            v=[r[key] for r in R if r['topic']==t and r['arm']==a]
            if v: M[i,j]=np.mean(v)
    return ts,M
def boot(M,fn,seed=0):
    r=np.random.default_rng(seed); n=len(M); x=np.array([fn(M[r.integers(0,n,n)]) for _ in range(B)]); return np.percentile(x,[2.5,97.5])
def diff(M,a,b):
    """Paired: only topics where both arms have data (a safety stop removes a cell, never a whole arm)."""
    i,j=ARMS.index(a),ARMS.index(b); M=M[~np.isnan(M[:,i])&~np.isnan(M[:,j])]; f=lambda m: m[:,i].mean()-m[:,j].mean(); return f(M),boot(M,f)
def verdict(d,lo,hi,base):
    m=min(0.05,base/3)
    return ('better' if lo>0 else 'worse' if hi<0 else 'same or better' if lo>-m else 'not settled'),m
if __name__=='__main__':
    stage,jt=sys.argv[1:3]; R=rows(stage,jt); C=controls(R); X=[r for r in R if not r['arm'].startswith('ctl')]; out=dict(controls=C,n={a:sum(r['arm']==a for r in X) for a in ARMS},unchecked=sum(r['unchecked'] for r in X)); print('controls',C,'| candidates',out['n'],'| unchecked',out['unchecked'])
    for key in ('new_field','new_corpus','held','covered','first_hit','n_strong'):
        ts,M=table(X,key); mu=np.nanmean(M,0); out[key]={}
        print(f'\n{key} ({len(ts)} topics)'); 
        for j,a in enumerate(ARMS): lo,hi=boot(M,lambda m:np.nanmean(m[:,j])); out[key][a]=[float(mu[j]),float(lo),float(hi)]; print(f'  {a:7s} {mu[j]:.3f}  [{lo:.3f}, {hi:.3f}]')
        for a,b in (('SKILL','TVA'),('SKILL','HYBRID'),('TVA','RANDOM'),('SKILL','PLAIN'),('SKILL','CLOSED'),('HYBRID','PLAIN')):
            d,(lo,hi)=diff(M,a,b); v,m=verdict(d,lo,hi,mu[ARMS.index(b)]); out[key][f'{a}-{b}']=[float(d),float(lo),float(hi),v,float(m)]; print(f'  {a}-{b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]'+(f'  -> {v} (margin {m:.3f})' if key in('new_field','new_corpus') else ''))
    (ROOT/f'results/analysis_{stage}_{jt}.json').write_text(json.dumps(out,indent=1))
