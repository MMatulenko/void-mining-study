"""Test B judging, one blind call per candidate (PLAN log 2026-12-23 14:20).
List = 8 nearest corpus papers + 10 nearest earlier field papers (home categories, not in corpus) + 12 nearest later papers, shuffled, no dates or groups."""
import json, random, zlib, glob, numpy as np
import llm, judge
from data import ROOT, text; from topics import T, load, CUT_B
from sklearn.feature_extraction.text import TfidfVectorizer
K=dict(corpus=8,field=10,later=12)
SYS=judge.SYS.split('# Papers')[0].replace('Check every proposal against the whole list. Most proposals have no strong match; some have several. Judge every proposal on its own, and ignore writing style.','Check the proposal against every paper in the list. Most proposals have no strong match; some have several. Ignore writing style.')
ASK='''# Proposal
{p}

# Papers
{d}

Which papers strongly match the proposal, and which partially? End your reply with one JSON block and nothing after it:
```json
{{"strong":[],"partial":[]}}
```'''
class Pools:
    """Per topic: ids and vectors of corpus, field (earlier, home categories, not corpus) and later papers, plus a TF-IDF space over all three."""
    def __init__(self,sp,topics):
        self.by={r['id']:r for r in load()}; ids,D=[],[]
        for f in sorted(glob.glob(str(ROOT/'data/vec_all/[0-9]*.npz'))): z=np.load(f); ids+=z['ids'].tolist(); D.append(z['D'])
        self.row={i:k for k,i in enumerate(ids)}; self.D=np.vstack(D).astype(np.float32); self.D/=np.linalg.norm(self.D,axis=1,keepdims=True); self.P={}
        for t in topics:
            cs=T[t][0]; home=[r for r in self.by.values() if any(c==h or c.startswith(h+'.') for c in r['cats'] for h in cs) and r['id'] in self.row]
            cor=[d['id'] for d in sp[t]['corpus']]; cset=set(cor)
            g=dict(corpus=cor,field=[r['id'] for r in home if r['date']<CUT_B and r['id'] not in cset],later=[r['id'] for r in home if r['date']>=CUT_B])
            allids=[i for v in g.values() for i in v]; tf=TfidfVectorizer(ngram_range=(1,2),stop_words='english',sublinear_tf=True,min_df=2).fit([text(self.by[i]) for i in allids])
            self.P[t]=dict(ids=g,tf=tf,X={k:tf.transform([text(self.by[i]) for i in v]) for k,v in g.items()},E={k:self.D[[self.row[i] for i in v]] for k,v in g.items()})
    def nearest(self,t,q,qv,grp,k,exclude=()):
        P=self.P[t]; ids=P['ids'][grp]; w=(P['X'][grp]@P['tf'].transform([q]).T).toarray().ravel(); e=P['E'][grp]@qv; out=[]
        for a,b in zip(np.argsort(-w),np.argsort(-e)):
            for i in (a,b):
                if ids[i] not in out and ids[i] not in exclude and len(out)<k: out.append(ids[i])
            if len(out)>=k: break
        return out
def judge_one(pools,key,t,cand,qv,model='claude-opus-5-6',effort='medium'):
    L=[(g,i) for g in K for i in pools.nearest(t,cand,qv,g,K[g])]; random.Random(zlib.crc32(key.encode())).shuffle(L); by=pools.by
    u=ASK.format(p=cand,d='\n\n'.join(f"[{n+1}] {by[i]['title']}\n{by[i]['abstract']}" for n,(_,i) in enumerate(L)))
    for a in range(3):
        j=llm.last_json(llm.call(key+(f'_r{a}' if a else ''),SYS,u+(f'\n(Attempt {a+1}.)' if a else ''),model,effort,cache=False))
        if isinstance(j,dict) and 'strong' in j and 'partial' in j: break
    else: raise RuntimeError(key)
    pick=lambda v:[[L[int(x)-1][1],L[int(x)-1][0]] for x in v or [] if str(x).isdigit() and 1<=int(x)<=len(L)]
    return dict(shown=[[i,g] for g,i in L],strong=pick(j['strong']),partial=pick(j['partial']))
def outcome(r,partial_counts):
    s={g for _,g in r['strong']}; p={g for _,g in r['partial']}; later=('later' in s) or (partial_counts and 'later' in p)
    return dict(covered='corpus' in s,known='field' in s and 'corpus' not in s,hit=later and not s&{'corpus','field'},hit_strong='later' in s and not s&{'corpus','field'},partly_covered=bool({'corpus'}&(s|p)),void_hit=(('later' in s) or ('later' in p)) and not ({'corpus'}&(s|p)) and 'field' not in s)
