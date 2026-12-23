"""Embedding cache: data/vec.npz (dense, float16) + data/sparse.json, keyed by paper id. Run to fill for every split."""
import json, numpy as np, pathlib, sys
from data import ROOT, text
from topics import T
DEV=['accessibility','mental_health','conv_search','data_vis','smart_contracts']
def store():
    f=ROOT/'data/vec.npz'
    if not f.exists(): return {}, {}
    z=np.load(f,allow_pickle=False); D=dict(zip(z['ids'].tolist(),z['D'].astype(np.float32))); return D, json.loads((ROOT/'data/sparse.json').read_text())
def save(D,S):
    ids=list(D); np.savez(ROOT/'data/vec.tmp.npz',ids=np.array(ids),D=np.array([D[i] for i in ids]).astype(np.float16)); (ROOT/'data/vec.tmp.npz').rename(ROOT/'data/vec.npz'); (ROOT/'data/sparse.json').write_text(json.dumps(S))
def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
def get(ds,D,S): return unit(np.array([D[d['id']] for d in ds])), [[(int(t),float(w)) for t,w in S[d['id']]] for d in ds]
if __name__=='__main__':
    import embed
    sp=json.loads((ROOT/'data/splits.json').read_text()); D,S=store(); need={}
    for n in T: need['anchor:'+n]=T[n][2]
    for n,s in sp.items():
        gs=[s[g] for g in('corpus','held','future')] if s['n_post']>=8 and s['n_pre']>=90 else []
        if n in DEV: gs+=[s['dev'][g] for g in('corpus','held','future')]
        for g in gs:
            for d in g: need[d['id']]=text(d)
    if len(sys.argv)>1:   # 'rest': unsampled pre-cutoff papers, needed only for the second look
        from topics import load
        by={m['id']:m for m in load()}
        for n,s in sp.items():
            if n not in DEV and s['n_post']>=20 and s['n_pre']>=120 or n in('data_vis','smart_contracts','mental_health'):
                for i in s['rest']: need[i]=text(by[i])
    todo=[k for k in need if k not in D]; print('todo',len(todo),flush=True)
    for i in range(0,len(todo),640):
        ks=todo[i:i+640]; d,s=embed.encode([need[k] for k in ks],bs=16)
        for k,x,y in zip(ks,d,s): D[k]=x; S[k]=y
        save(D,S); print(i+len(ks),flush=True)
    print('VEC DONE',flush=True)
