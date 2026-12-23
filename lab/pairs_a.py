"""Test A data: concept pairs never seen together before the cutoff; label = seen together after it. No judge.
vocab  : candidate phrases from pre-cutoff text -> Sonnet keeps specific technical concepts and lists aliases (sees phrases only).
build  : pairs, labels, popularity-matched negatives, batches of 40 (10 positive, 30 negative)."""
import sys, json, re, collections, math, random, zlib, numpy as np
import llm
from data import ROOT, text; from topics import load, CUT
CATS=dict(se='cs.SE',cr='cs.CR',ir='cs.IR',hc='cs.HC',qbio='q-bio',me='stat.ME',db='cs.DB',dc='cs.DC',econ='econ',ro='cs.RO')
FIELD=dict(se='software engineering',cr='computer security and cryptography',ir='information retrieval and recommendation',hc='human-computer interaction',qbio='quantitative biology',me='statistical methodology',db='databases and data management',dc='distributed and parallel computing',econ='economics',ro='robotics')
STOP=set('the a an of and or in on for to with by from as is are be we our this that these those it its at into than then which who while such can could may via using use used based between across their they has have had not no more most both each other over under also show shows propose proposed paper study results result approach approaches method methods existing novel new however within without through during per all any two three one first second i.e e.g et al state art'.split())
def norm(w): return w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith(('ss','us','is')) else w
def toks(t): return [norm(w) for w in re.findall(r"[a-z0-9][a-z0-9\-\+]*",t.lower().replace('’',"'"))]
def grams(t,N=4):
    w=toks(t); return {' '.join(w[i:i+n]) for n in range(1,N+1) for i in range(len(w)-n+1)}
def incat(m,c): return any(x==c or x.startswith(c+'.') for x in m['cats'])
def vocab():
    R=load(); df_all=collections.Counter(); docs={}
    for k,c in CATS.items(): docs[k]=[grams(text(m),3) for m in R if m['date']<CUT and incat(m,c)]
    tot=collections.Counter()
    for k in docs:
        for g in docs[k]: tot.update(g)
    n=sum(map(len,docs.values()))
    def one(k):
        c=collections.Counter()
        for g in docs[k]: c.update(g)
        nk=len(docs[k]); lo=max(15,nk*0.002); cand=[]
        for g,x in c.items():
            w=g.split()
            if x<lo or x>nk*0.12 or w[0] in STOP or w[-1] in STOP or len(g)<3 or g.replace(' ','').isdigit(): continue
            lift=(x/nk)/(tot[g]/n)
            if len(w)==1 and lift<2.5: continue
            cand.append((x*(1+0.5*(len(w)-1))*min(lift,4),g))
        cand=[g for _,g in sorted(cand,reverse=True)[:700]]; t=llm.call(f'vocab/{k}','You curate a glossary of research concepts.',f'Below are phrases that are frequent in recent {FIELD[k]} abstracts (lower case, plurals cut).\n\n'+'\n'.join(cand)+f'''\n\nKeep the phrases that name one specific technical concept: a method, object, problem, material, population, setting or measurement that a paper could be about. Drop generic words, fragments, and phrases so broad that they describe the whole field. Merge phrases that mean the same thing into one entry, and add common spellings, abbreviations and synonyms as aliases even if they are not in the list. Aim for 200 to 280 entries.

Your whole reply is one JSON block:
```json
[{{"name":"<concept>","aliases":["<phrase>","<phrase>"]}}]
```''','claude-sonnet-5-6','low'); return k,llm.last_json(t)
    V=dict(x for x in llm.pmap(one,[(k,) for k in CATS],4) if x); (ROOT/'data/vocab.json').write_text(json.dumps(V)); print({k:len(v) for k,v in V.items()})
def occurrences(R,k,v):
    al={}
    for i,e in enumerate(v):
        for a in {e['name'],*e.get('aliases',[])}:
            g=' '.join(toks(a))
            if g and len(g.split())<=4: al.setdefault(g,i)
    return [(m['date'],m['id'],sorted({al[g] for g in grams(text(m)) if g in al})) for m in R if incat(m,CATS[k])]
def make(occ,n,cut,end,seed,batches,npos=10,nneg=30,mindf=15):
    pre=np.zeros((n,n),np.int32); post=np.zeros((n,n),np.int32)
    for d,_,c in occ:
        if d<cut: pre[np.ix_(c,c)]+=1
        elif d<end: post[np.ix_(c,c)]+=1
    df=pre.diagonal().copy(); ok=df>=mindf; adj=(pre>0)&~np.eye(n,dtype=bool); w=np.where(df>1,1/np.log(np.maximum(df,2)),0)
    aa=(adj*w)@adj.T; cn=adj.astype(int)@adj.T.astype(int); i,j=np.triu_indices(n,1); m=ok[i]&ok[j]&(pre[i,j]==0)&(cn[i,j]>=3); i,j=i[m],j[m]; y=post[i,j]>0
    X=np.stack([np.log(np.minimum(df[i],df[j])),np.log(np.maximum(df[i],df[j]))],1); r=np.random.default_rng(seed); P=np.where(y)[0]; r.shuffle(P); N=set(np.where(~y)[0].tolist()); out=[]
    for p in P[:batches*npos]:
        na=np.fromiter(N,int); d=np.abs(X[na]-X[p]).sum(1); pick=na[np.argsort(d+r.uniform(0,.02,len(na)))[:nneg//npos]]; N-=set(pick.tolist()); out.append((p,pick))
    rows=[]
    for b in range(len(out)//npos):
        ch=out[b*npos:(b+1)*npos]; ix=[(p,1) for p,_ in ch]+[(q,0) for _,q in ch for q in q]; r.shuffle(ix); rows.append([dict(a=int(i[x]),b=int(j[x]),y=int(l),dfa=int(df[i[x]]),dfb=int(df[j[x]]),aa=float(aa[i[x],j[x]]),cn=int(cn[i[x],j[x]])) for x,l in ix])
    return rows,dict(pairs=int(len(i)),positives=int(y.sum()),concepts=int(ok.sum()))
def build():
    R=load(); V=json.loads((ROOT/'data/vocab.json').read_text()); out={}
    for k,v in V.items():
        o=occurrences(R,k,v); te,c1=make(o,len(v),CUT,'9999',zlib.crc32(k.encode()),5); tr,c2=make(o,len(v),'2026-09-01',CUT,zlib.crc32((k+'t').encode()),12); out[k]=dict(test=te,train=tr); print(k,'docs',len(o),'test',c1,'batches',len(te),'| train',c2,'batches',len(tr),flush=True)
    (ROOT/'data/pairs_a.json').write_text(json.dumps(out))
if __name__=='__main__': dict(vocab=vocab,build=build)[sys.argv[1]]()
