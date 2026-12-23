"""Skill v1 vs v2 (PLAN log 2026-12-23 19:xx). python lab/v2.py <plumb|gen|judge|analyse>
v2 is a new arm SKILL2, run like SKILL (same generator, corpus, seeds) and judged like every other candidate (same Sonnet judge, prompt, lists).
Saved results of the main test are read, never rewritten."""
import sys, json, collections, numpy as np
import llm, generate as g, run as R
from data import ROOT
N=6; SEEDS=4; SKIP={'drug_discovery'}   # drug_discovery: every arm was stopped in generation, so no comparison can use it
def winner(hit_verdict,known_hi):
    """Fixed in advance. v2 replaces v1 if it finds clearly more later-confirmed ideas without adding 5+ points of already-published ones,
    or ties on those and clearly adds fewer already-published ones. Otherwise the incumbent stays."""
    if hit_verdict=='better' and known_hi<0.05: return 'v2'
    if hit_verdict=='same or better' and known_hi<0: return 'v2'
    return 'v1'
def setup():
    sp=json.loads((ROOT/'data/splits.json').read_text()); return sp,[t for t in R.topics('test',sp) if t not in SKIP]
def plumb(tag='plumb_v2',topic='data_vis'):
    sp,_=setup(); r=g.run('SKILL2',topic,0,sp[topic],None,model=R.GEN,tag=tag); print(json.dumps(r,indent=1)); print('spent',round(llm.spent(),2))
def gen():
    sp,ts=setup(); jobs=[('SKILL2',t,s,sp[t],None) for t in ts for s in range(SEEDS)]; f=lambda *j: g.run(*j,model=R.GEN,tag='test')
    out=[r for r in llm.pmap(f,[j for j in jobs if j[2]==0],N)+llm.pmap(f,[j for j in jobs if j[2]],N) if r]   # seed 0 first: the rest read the corpus from cache
    (ROOT/'results/cands_test_v2.json').write_text(json.dumps(out)); print('runs ok',len(out),'of',len(jobs),'spent',round(llm.spent(),2),flush=True)
def judge():
    import judge2, embed
    sp,ts=setup(); model,eff=R.JUDGES['sonnet']
    C=[dict(arm=r['arm'],topic=r['topic'],seed=r['seed'],rank=c['rank'],src=None,kind=c.get('kind'),text=f"{c['topic'].rstrip('.')}. {c['description']}") for r in json.loads((ROOT/'results/cands_test_v2.json').read_text()) for c in r['cands']]
    key=lambda c:f"j2_test_sonnet/{c['topic']}/{c['arm']}_s{c['seed']}_{c['rank']}"
    stopped={json.loads(l)['key'] for l in open(ROOT/'runs/ledger.jsonl') if json.loads(l).get('stopped')}; C=[c for c in C if key(c) not in stopped]   # a stopped call is never sent again
    Q,_=embed.encode([c['text'] for c in C],sparse=False); pools=judge2.Pools(sp,ts); print('candidates',len(C),'(stopped earlier, not re-sent:',len(stopped&{key(c) for c in C}) ,')',flush=True)
    def one(c,q): return {**c,**judge2.judge_one(pools,key(c),c['topic'],c['text'],q,model,eff)}
    R_=llm.pmap(one,list(zip(C,Q)),N); (ROOT/'results/judged2_test_v2_sonnet.json').write_text(json.dumps([r for r in R_ if r])); print('judged',sum(r is not None for r in R_),'of',len(C),'spent',round(llm.spent(),2),flush=True)
def analyse():
    import analyse as A, analyse2 as B
    if 'SKILL2' not in A.ARMS: A.ARMS.append('SKILL2')
    kind={(r['topic'],r['seed'],r['rank']):r.get('kind') for r in json.loads((ROOT/'results/judged2_test_v2_sonnet.json').read_text())}
    X=[r for r in B.rows('test','sonnet',True) if not r['arm'].startswith('ctl')]+B.rows('test','v2_sonnet',True); out={}
    pairs=[('SKILL2','SKILL'),('SKILL2','PLAIN'),('SKILL2','CLOSED'),('SKILL2','TVA'),('SKILL2','HYBRID'),('SKILL','PLAIN')]
    for key in ('hit','hit_aug','hit_strong','void_hit','known','covered','partly_covered'):
        ts,M=A.table(X,key); mu=np.nanmean(M,0); out[key]={}; print(f'\n{key} ({len(ts)} topics)')
        for j,a in enumerate(A.ARMS): lo,hi=A.boot(M,lambda m:np.nanmean(m[:,j])); out[key][a]=[float(mu[j]),float(lo),float(hi)]; print(f'  {a:7s} {mu[j]:.3f} [{lo:.3f}, {hi:.3f}]')
        for a,b in pairs:
            i,k=A.ARMS.index(a),A.ARMS.index(b); ok=~np.isnan(M[:,i])&~np.isnan(M[:,k]); d,(lo,hi)=A.diff(M,a,b); v,m=A.verdict(d,lo,hi,mu[k]); dd=M[ok,i]-M[ok,k]
            out[key][f'{a}-{b}']=dict(d=float(d),lo=float(lo),hi=float(hi),verdict=v,margin=float(m),topics=int(ok.sum()),ahead=int((dd>0).sum()),behind=int((dd<0).sum()))
            print(f'  {a}-{b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] on {ok.sum()} topics, ahead {(dd>0).sum()} behind {(dd<0).sum()}'+(f' -> {v}' if key in('hit','hit_aug','hit_strong') else ''))
    w=winner(out['hit']['SKILL2-SKILL']['verdict'],out['known']['SKILL2-SKILL']['hi']); out['winner']=w
    V=[r for r in X if r['arm']=='SKILL2']; byk=collections.defaultdict(list)
    for r in V: byk[(kind.get((r['topic'],r['seed'],r['rank'])) or '?').lower()].append(r)
    out['by_kind']={k:dict(n=len(v),hit=float(np.mean([r['hit'] for r in v])),known=float(np.mean([r['known'] for r in v])),void_hit=float(np.mean([r['void_hit'] for r in v]))) for k,v in byk.items()}
    ts,M=A.table([r for r in X if r['rank']==1],'hit'); out['hit_rank1']={a:float(np.nanmean(M[:,j])) for j,a in enumerate(A.ARMS)}
    usd=sum(json.loads(l)['usd'] for l in open(ROOT/'runs/ledger.jsonl') if json.loads(l)['key'].startswith('test/SKILL2/'))
    out['gen_usd_v2']=usd; out['usd_per_hit_v2']=usd/max(1,sum(r['hit'] for r in V))
    print('\nby kind',json.dumps(out['by_kind'],indent=1),'\nrank-1 hit',{a:round(v,3) for a,v in out['hit_rank1'].items()},'\nv2 generation USD %.2f, per hit %.3f'%(usd,out['usd_per_hit_v2']),'\nWINNER (rule fixed in advance):',w)
    (ROOT/'results/analysis_v2.json').write_text(json.dumps(out,indent=1)); return out
if __name__=='__main__': dict(plumb=plumb,gen=gen,judge=judge,analyse=analyse)[sys.argv[1]](*sys.argv[2:])
