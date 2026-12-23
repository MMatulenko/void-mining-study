"""python lab/run.py <gen|judge|second> <pilot|test> [judge model tag]"""
import sys, json, random, zlib, pathlib, numpy as np
import llm, judge, second, generate as g
from data import ROOT; from topics import T, load; from vec import store, get, DEV, unit; from tva import voids, funnel, Params
GEN='claude-fable-5-2'
N=4   # calls at once; the machine is shared with other sessions
SEEDS=dict(SKILL=4,TVA=4,HYBRID=4,PLAIN=2,RANDOM=2,CLOSED=2)
JUDGES=dict(opus300=('claude-opus-5-6','medium'),opus=('claude-opus-5-6','medium'),sonnet=('claude-sonnet-5-6','medium'))
def topics(stage,sp):
    if stage.startswith('pilot'): return ['data_vis','smart_contracts','mental_health']
    return [n for n in T if n not in DEV and sp[n]['n_post']>=40 and sp[n]['n_pre']>=120]
def tva_pairs(sp,ts,V):
    p=Params(**json.loads((ROOT/'results/tuned.json').read_text())['params']); out={}
    for t in ts:
        D,S=get(sp[t]['corpus'],*V); q=unit(V[0]['anchor:'+t]); vs,c=voids(D,S,q,p,20); rel=D@q; tau=max(np.percentile(rel,p.dom_pct),p.dom_floor)
        out[t]=dict(voids=vs,counts=c,pool=[int(i) for i in np.where(rel>tau)[0]])
    return out
def gen(stage,sp,ts):
    P=tva_pairs(sp,ts,store()); (ROOT/f'results/pairs_{stage}.json').write_text(json.dumps(P)); print({t:(len(P[t]['voids']),P[t]['counts']) for t in ts},flush=True)
    seeds=SEEDS if stage.startswith('test') else {a:1 for a in SEEDS}; jobs=[]
    for t in ts:
        for arm,k in seeds.items():
            for s in range(k):
                vs=P[t]['voids'] if arm in('TVA','HYBRID') else g.matched_random(P[t]['voids'],P[t]['pool'],t,s) if arm=='RANDOM' else None; jobs.append((arm,t,s,sp[t],vs))
    # first corpus-reading call of each topic alone, so the rest read it from cache
    lead=[j for j in jobs if j[0]=='PLAIN' and j[2]==0]; rest=[j for j in jobs if not(j[0]=='PLAIN' and j[2]==0)]
    f=lambda *j: g.run(*j,model=GEN,tag=stage); R=llm.pmap(f,lead,N)+llm.pmap(f,rest,N); ok=[r for r in R if r]
    (ROOT/f'results/cands_{stage}.json').write_text(json.dumps(ok)); print('runs ok',len(ok),'of',len(jobs),'spent',round(llm.spent(),2),flush=True)
def flat(stage): return [dict(arm=r['arm'],topic=r['topic'],seed=r['seed'],rank=c['rank'],text=f"{c['topic'].rstrip('.')}. {c['description']}") for r in json.loads((ROOT/f'results/cands_{stage}.json').read_text()) for c in r['cands']]
def do_judge(stage,sp,ts,jt):
    C=flat(stage); model,eff=JUDGES[jt]; group=lambda t:T[t][0][0].split('.')[0]+('x' if t in('rag','rec_sequential','vector_db','conv_search') else ''); ctl={t:judge.rewrites(t,sp[t]) for t in ts} if False else dict(zip(ts,llm.pmap(lambda t:judge.rewrites(t,sp[t]),[(t,) for t in ts],N)))
    jobs=[]
    for t in ts:
        r=random.Random(zlib.crc32(('foreign'+t).encode())); other=[c for c in C if T[c['topic']][0][0]!=T[t][0][0] and group(c['topic'])!=group(t)] or [c for c in C if c['topic']!=t]
        fo=[{**c,'arm':'ctl_foreign','src':c['topic'],'topic':t} for c in r.sample(other,2)]
        for i,ch in enumerate(judge.pack([c for c in C if c['topic']==t]+(ctl[t] or [])+fo,zlib.crc32(('pack'+t).encode()))): jobs.append((t,sp[t],ch,i,model,eff,f'judge_{stage}_{jt}'))
    R=llm.pmap(judge.judge_chunk,[j for j in jobs if j[3]==0],N)+llm.pmap(judge.judge_chunk,[j for j in jobs if j[3]],N)
    out=[x for r in R if r for x in r]; (ROOT/f'results/judged_{stage}_{jt}.json').write_text(json.dumps(out)); print('judged',len(out),'chunks failed',sum(r is None for r in R),'spent',round(llm.spent(),2),flush=True)
def do_second(stage,sp,ts,jt):
    """Every candidate with a strong later (or held-out) match and no strong corpus match in the first pass."""
    J=json.loads((ROOT/f'results/judged_{stage}_{jt}.json').read_text()); byid={m['id']:m for m in load()}; V=store(); todo=[r for r in J if not r['arm'].startswith('ctl') and {x for _,x in r['strong']}&{'future','held'} and 'corpus' not in {x for _,x in r['strong']}]
    import embed; Q,_=embed.encode([r['text'] for r in todo],sparse=False); print('second looks',len(todo),flush=True)
    def one(r,q):
        s=sp[r['topic']]; cl=lambda grp:[byid[i] for i,x in r['strong'] if x==grp]; claimed={i for i,_ in r['strong']}; rest=[byid[i] for i in s['rest'] if i in V[0]]
        G=dict(future=cl('future')[:3],held=cl('held')[:3],corpus=second.nearest(r['text'],q,s['corpus'],V[0],8),rest=second.nearest(r['text'],q,rest+[d for d in s['held'] if d['id'] not in claimed],V[0],8))
        return {**r,'second':second.look(f"second_{stage}_{jt}/{r['topic']}/{r['arm']}_s{r['seed']}_{r['rank']}",r['text'],G,*JUDGES['opus'])}
    R=llm.pmap(one,list(zip(todo,Q)),N); (ROOT/f'results/second_{stage}_{jt}.json').write_text(json.dumps([r for r in R if r])); print('done',sum(r is not None for r in R),'of',len(todo),'spent',round(llm.spent(),2),flush=True)
def do_judge2(stage,sp,ts,jt='opus'):
    import judge2, embed
    C=flat(stage); model,eff=JUDGES[jt]; fam=lambda t:T[t][0][0].split('.')[0]
    ctl=dict(zip(ts,llm.pmap(lambda t:judge.rewrites(t,sp[t],tag=f'ctl_{stage}'),[(t,) for t in ts],N))); X=list(C)
    for t in ts:
        r=random.Random(zlib.crc32(('foreign'+t).encode())); other=[c for c in C if fam(c['topic'])!=fam(t)] or [c for c in C if c['topic']!=t]
        X+=[{**c,'arm':'ctl_foreign','src':c['topic'],'topic':t} for c in r.sample(other,2)]+(ctl[t] or [])
    if jt=='opus300':   # agreement sample: a random 300 real candidates, re-judged by Opus
        X=[c for c in C]; random.Random(7).shuffle(X); X=X[:300]
    Q,_=embed.encode([c['text'] for c in X],sparse=False); pools=judge2.Pools(sp,ts); print('candidates',len(X),flush=True)
    def one(c,q): return {**{k:c.get(k) for k in('arm','topic','seed','rank','src','text')},**judge2.judge_one(pools,f"j2_{stage}_{jt}/{c['topic']}/{c['arm']}_s{c['seed']}_{c['rank']}"+(f"_{c['src']}" if c['arm']=='ctl_foreign' else ''),c['topic'],c['text'],q,model,eff)}
    R=llm.pmap(one,list(zip(X,Q)),N); (ROOT/f'results/judged2_{stage}_{jt}.json').write_text(json.dumps([r for r in R if r])); print('judged',sum(r is not None for r in R),'of',len(X),'spent',round(llm.spent(),2),flush=True)
if __name__=='__main__':
    what,stage=sys.argv[1:3]; jt=sys.argv[3] if len(sys.argv)>3 else 'opus'; sp=json.loads((ROOT/'data/splits.json').read_text()); ts=topics(stage,sp); print(stage,len(ts),ts,flush=True)
    dict(judge2=lambda:do_judge2(stage,sp,ts,jt),gen=lambda:gen(stage,sp,ts),judge=lambda:do_judge(stage,sp,ts,jt),second=lambda:do_second(stage,sp,ts,jt))[what]()
