"""Test A scorers. `llm` runs the model scorers, `emb` the embedding scorers, `report` prints within-batch AUC with ranges."""
import sys, json, re, numpy as np
import llm
from data import ROOT; from pairs_a import FIELD
from generate import section, ROLE
P=json.loads((ROOT/'data/pairs_a.json').read_text()); V=json.loads((ROOT/'data/vocab.json').read_text())
STEPS=section('**Step 2','**Step 4')+'\n\n'+section('**Step 5','## Output format')
END='''\n\nGive every pair a score from 0 to 100 and use the whole scale, so the pairs can be ranked. Your whole reply is one JSON block, with every pair number once:
```json
{"1": 40, "2": 75}
```'''
def prompt(kind,k,b):
    pr='\n'.join(f"{i+1}. {V[k][x['a']]['name']} × {V[k][x['b']]['name']}" for i,x in enumerate(b)); f=FIELD[k]
    base=f'Below are 40 pairs of concepts from recent {f} papers (November 2025 to October 2026). Each concept is well covered on its own; no abstract in that period mentions both.\n\n{pr}\n\n'
    if kind=='plain': return base+'For each pair: how likely is it that a paper combining both concepts appears in the next two months?'+END
    return base+f'Goal (Step 0 anchor): find topics between two covered concepts that {f} researchers will take up and publish next. Judge each pair with these steps of the void-mining method.\n\n<method>\n{STEPS}\n</method>\n\nThe score is how strong the void between the two concepts is under this method: a real, reachable topic that serves the goal scores high; an obvious non-topic or an unrelated pair scores low.'+END
KINDS={'opus_skill':('claude-opus-5-6','skill'),'opus_plain':('claude-opus-5-6','plain'),'haiku_skill':('claude-haiku-5-5','skill')}
def llm_scores():
    jobs=[(n,k,i) for n in KINDS for k in P for i in range(len(P[k]['test']))]
    def one(n,k,i):
        m,kind=KINDS[n]; b=P[k]['test'][i]
        for a in range(3):
            j=llm.last_json(llm.call(f'a/{n}/{k}_{i}'+(f'_r{a}' if a else ''),ROLE,prompt(kind,k,b)+(f'\n(Attempt {a+1}.)' if a else ''),m,'medium'))
            if isinstance(j,dict) and all(str(q+1) in j for q in range(40)): return n,k,i,[float(j[str(q+1)]) for q in range(40)]
        raise RuntimeError(f'{n} {k} {i}')
    R=[r for r in llm.pmap(one,jobs,4) if r]; (ROOT/'results/a_llm.json').write_text(json.dumps(R)); print('A LLM DONE',len(R),'of',len(jobs),'spent',round(llm.spent(),2),flush=True)
def feats():
    import embed
    from itertools import combinations
    o={}
    for k in P:
        E,_=embed.encode([e['name'] for e in V[k]],sparse=False); q,_=embed.encode([FIELD[k]],sparse=False); q=q[0]; G=E@E.T; u=G[np.triu_indices(len(E),1)]; h,e=np.histogram(u,60); c=np.convolve(h,np.ones(5)/5,'same').argmax(); mode=(e[c]+e[c+1])/2; sd=u.std(); o[k]=(E,q,mode,sd)
    return o
def fvec(F,k,x):
    E,q,mode,sd=F[k]; a,b=E[x['a']],E[x['b']]; c=float(a@b); m=(a+b)/np.linalg.norm(a+b); n=E@m; n[[x['a'],x['b']]]=-1; return np.array([c,(c-mode)/sd,float(m@q),float(n.max()),float(a@q)*float(b@q)])
def auc(y,s):
    y=np.asarray(y); s=np.asarray(s,float); p=s[y==1][:,None]; n=s[y==0][None]; return ((p>n)+.5*(p==n)).mean()
def emb_scores():
    import itertools
    from sklearn.decomposition import PCA; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    F=feats(); X={(k,s):[np.array([fvec(F,k,x) for x in b]) for b in P[k][s]] for k in P for s in('train','test')}; Y={(k,s):[[x['y'] for x in b] for b in P[k][s]] for k in P for s in('train','test')}
    z=lambda v:(v-v.mean())/(v.std()+1e-9)
    H=lambda f,c0,wr,wm,wv: wr*z(f[:,2])-wm*z(np.abs(f[:,1]-c0))-wv*z(f[:,3])
    grid=list(itertools.product([-1,0,1,2],[0,1],[0,1,2],[-1,0,1])); tr=[np.mean([auc(y,H(f,*g)) for k in P for f,y in zip(X[k,'train'],Y[k,'train'])]) for g in grid]; best=grid[int(np.argmax(tr))]
    Z=np.vstack([F[k][0] for k in P]); pca=PCA(48,random_state=0).fit(Z); R=[]
    def rich(k,b,f):
        A=pca.transform(F[k][0][[x['a'] for x in b]]); B=pca.transform(F[k][0][[x['b'] for x in b]]); return np.hstack([f,A*B,np.abs(A-B)])
    TX=np.vstack([rich(k,b,f) for k in P for b,f in zip(P[k]['train'],X[k,'train'])]); TY=np.concatenate([y for k in P for y in Y[k,'train']]); clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.003,max_iter=3000)).fit(TX,TY)
    for k in P:
        for i,(b,f) in enumerate(zip(P[k]['test'],X[k,'test'])):
            R+=[('emb_cosine',k,i,f[:,0].tolist()),('emb_tva',k,i,H(f,0,1,1,1).tolist()),('emb_tva_tuned',k,i,H(f,*best).tolist()),('emb_trained',k,i,clf.decision_function(rich(k,b,f)).tolist()),('shared_neighbours',k,i,[x['aa'] for x in b]),('popularity',k,i,[x['dfa']*x['dfb'] for x in b])]
    (ROOT/'results/a_emb.json').write_text(json.dumps(R)); print('tuned on earlier split: centre,rel,marg,vac =',best,'train AUC %.3f'%max(tr),'default %.3f'%tr[grid.index((0,1,1,1))])
def report():
    S={}
    for f in('a_llm','a_emb'):
        for n,k,i,s in json.loads((ROOT/f'results/{f}.json').read_text()): S.setdefault(n,{})[(k,i)]=auc([x['y'] for x in P[k]['test'][i]],s)
    ks=list(P); r=np.random.default_rng(0); draws=[]
    for _ in range(4000): draws.append([(k,i) for k in r.choice(ks,len(ks)) for i in r.integers(0,5,5)])   # fields, then batches inside them
    out={}; bs={n:np.array([np.mean([S[n][x] for x in d if x in S[n]]) for d in draws]) for n in S}
    for n in sorted(S,key=lambda n:-np.mean(list(S[n].values()))): out[n]=[float(np.mean(list(S[n].values()))),*map(float,np.percentile(bs[n],[2.5,97.5])),len(S[n])]; print(f'{n:18s} AUC {out[n][0]:.3f} [{out[n][1]:.3f}, {out[n][2]:.3f}]  batches {len(S[n])}')
    for a,b in(('opus_skill','emb_tva'),('opus_skill','emb_tva_tuned'),('opus_skill','emb_cosine'),('opus_skill','emb_trained'),('opus_skill','opus_plain'),('opus_skill','haiku_skill')):
        com=set(S[a])&set(S[b]); m=lambda n,d:np.mean([S[n][x] for x in d if x in com]); d=np.array([m(a,q)-m(b,q) for q in draws[:2000]]); out[f'{a}-{b}']=[float(np.mean([S[a][x]-S[b][x] for x in com])),*map(float,np.percentile(d,[2.5,97.5])),len(com)]; print(f'{a} - {b}: %+.3f [%+.3f, %+.3f]  on %d shared batches'%tuple(out[f'{a}-{b}']))
    (ROOT/'results/analysis_a.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__': dict(llm=llm_scores,emb=emb_scores,report=report)[sys.argv[1]]()
