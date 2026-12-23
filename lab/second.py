"""Second look at every provisional hit: the claimed later paper plus the nearest corpus papers and the nearest pre-cutoff papers that were in no set.
Purpose: a match the first judge overlooked in 290 abstracts must not become a hit, and a topic the field already had must not count as foresight."""
import json, random, zlib, numpy as np
import llm, judge
from sklearn.feature_extraction.text import TfidfVectorizer
from data import text
SYS=judge.SYS.split('# Papers')[0]+'The papers are given with the proposal.'
ASK='''# Proposal
{p}

# Papers
{d}

Which of these papers strongly match the proposal, and which partially? End your reply with one JSON block and nothing after it:
```json
{{"strong":[],"partial":[]}}
```'''
def nearest(q,qv,ds,V,k):
    """Union of the k/2 nearest by word overlap and the k/2 nearest by embedding, so neither retrieval style decides alone."""
    if not ds: return []
    X=TfidfVectorizer(ngram_range=(1,2),stop_words='english',sublinear_tf=True).fit_transform([text(d) for d in ds]+[q]); w=(X[:-1]@X[-1].T).toarray().ravel(); e=np.array([V[d['id']] for d in ds])@qv
    out=[]
    for a,b in zip(np.argsort(-w),np.argsort(-e)):
        for i in(a,b):
            if i not in out and len(out)<k: out.append(int(i))
    return [ds[i] for i in out]
def look(key,cand,groups,model='claude-opus-5-6',effort='medium'):
    """groups: {name:[docs]}. Returns {name: any strong match}."""
    L=[(g,d) for g,ds in groups.items() for d in ds]; random.Random(zlib.crc32(key.encode())).shuffle(L)
    u=ASK.format(p=cand,d='\n\n'.join(f"[{i+1}] {d['title']}\n{d['abstract']}" for i,(_,d) in enumerate(L)))
    for a in range(3):
        j=llm.last_json(llm.call(key+(f'_r{a}' if a else ''),SYS,u+(f'\n(Attempt {a+1}.)' if a else ''),model,effort))
        if isinstance(j,dict) and 'strong' in j: break
    else: raise RuntimeError(key)
    st=[L[int(i)-1] for i in j['strong'] if str(i).isdigit() and 1<=int(i)<=len(L)]
    return {g:[d['id'] for h,d in st if h==g] for g in groups}
