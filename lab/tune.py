"""Tune the settings the paper withholds, on DEV topics with an earlier split only (corpus < 2026-08, future 2026-08..10).
Goal = the geometry's own claim: the voids it picks get filled. Fill gain of a pair = max cos(midpoint, later papers) - max cos(midpoint, corpus minus A,B).
No LLM, no paper dated after 2026-10-31 is touched."""
import json, itertools, numpy as np, random
from data import ROOT; from vec import store, get, DEV; from tva import Params, voids
from generate import random_pairs
def fill(D,F,vs):
    M=np.array([D[v['a']]+D[v['b']] for v in vs]); M/=np.linalg.norm(M,axis=1,keepdims=True); occ=M@D.T
    for i,v in enumerate(vs): occ[i,v['a']]=occ[i,v['b']]=-1
    return (M@F.T).max(1), occ.max(1)
def world(s,n,V):
    D,S=get(s['corpus'],*V); F,_=get(s['future'],*V); H,_=get(s['held'],*V); return D,S,np.vstack([F,H]),V[0]['anchor:'+n]/np.linalg.norm(V[0]['anchor:'+n])
def evaluate(W,p):
    r=[]
    for n,(D,S,F,q) in W.items():
        vs,_=voids(D,S,q,p,20)
        if len(vs)<10: return -9,0,0
        f,o=fill(D,F,vs); r.append(((f-o).mean(),(f>o).mean(),f.mean()))
    return tuple(np.mean(r,0))
if __name__=='__main__':
    V=store(); sp=json.loads((ROOT/'data/splits.json').read_text()); W={n:world(sp[n]['dev'],n,V) for n in DEV}
    for n,(D,S,F,q) in W.items(): print(n,len(D),len(F))
    R=[]
    for n,(D,S,F,q) in W.items():
        for s in range(20): f,o=fill(D,F,random_pairs(len(D),n,s)); R.append(((f-o).mean(),(f>o).mean(),f.mean()))
    print('random pairs   gain %.4f filled %.3f reach %.3f'%tuple(np.mean(R,0)))
    print('paper-like default gain %.4f filled %.3f reach %.3f'%evaluate(W,Params()))
    grid=dict(dom_pct=[0,30,60],band_c=[-1.0,0.0,1.0],band_w=[0.75,1.5],vac_pct=[25,50],w_rel=[0,1],w_marg=[0,1],w_vac=[0,1,2]); ks=list(itertools.product(*grid.values())); out=[]
    # per-topic score of every setting; criterion = share of voids where a later paper lies closer to the midpoint than any corpus paper but A and B
    per=np.array([[evaluate({n:W[n]},Params(**dict(zip(grid,c))))[1] for n in W] for c in ks]); gain=np.array([evaluate(W,Params(**dict(zip(grid,c))))[0] for c in ks])
    m=per.mean(1); best=np.lexsort((-gain,-m))[0]; loto=[]
    for t in range(per.shape[1]): o=np.delete(per,t,1).mean(1); loto.append(per[np.lexsort((-gain,-o))[0],t])
    for i in np.lexsort((-gain,-m))[:8]: print('filled %.3f gain %.4f'%(m[i],gain[i]),dict(zip(grid,ks[i])))
    print('settings tried',len(ks),'median filled %.3f'%np.median(m),' leave-one-topic-out filled %.3f'%np.mean(loto))
    (ROOT/'results/tuned.json').write_text(json.dumps(dict(params=dict(zip(grid,ks[best])),filled=m[best],loto=float(np.mean(loto)),n_settings=len(ks)),indent=1))
