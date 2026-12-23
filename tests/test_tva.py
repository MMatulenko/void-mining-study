import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'lab'))
import numpy as np
from tva import voids, funnel, Params, stop_tokens
def unit(x): x=np.asarray(x,float); return x/np.linalg.norm(x,axis=-1,keepdims=True)
def world(occupied,share=True,seed=0):
    """Two clusters around orthogonal-ish topics A and B, a target near both; optionally a doc sitting on the A-B midpoint."""
    r=np.random.default_rng(seed); d=64; q=unit(r.normal(size=d)); u=unit(r.normal(size=d)); v=unit(r.normal(size=d))
    a=unit(q+0.8*u); b=unit(q+0.8*v); D=[a,b]; S=[[(1,.9),(2,.8)],[(1 if share else 9,.9),(3,.8)]]
    for i in range(40): D.append(unit(q*0.9+0.9*unit(r.normal(size=d)))); S.append([(100+i,.9)])
    if occupied: D.append(unit(a+b)); S.append([(500,.9)])
    return np.array(D),S,q
P=Params(dom_pct=0,dom_floor=-1,band_w=50,vac_pct=100)
def has(occupied,share,p=P): D,S,q=world(occupied,share); A,B,_,_,_=funnel(D,S,q,p); return (0,1) in set(zip(A.tolist(),B.tolist()))
def test_open_void_found(): assert has(False,True)
def test_no_shared_token_rejected(): assert not has(False,False)
def test_no_shared_token_allowed_when_lexical_off(): assert has(False,False,Params(**{**P.__dict__,'lexical':False}))
def test_occupied_midpoint_scores_higher_occupancy():
    out=[]
    for occ in (False,True):
        D,S,q=world(occ); A,B,f,_,_=funnel(D,S,q,P); i=list(zip(A.tolist(),B.tolist())).index((0,1)); out.append(f['occ'][i])
    assert out[1]>0.999 and out[0]<0.95
def test_vacancy_threshold_drops_occupied():
    r=np.random.default_rng(1); D,S,q=world(True); S=[[(1,.9)]]*len(D); p=Params(dom_pct=0,dom_floor=-1,band_w=50,vac_pct=50,lexical=False)
    A,B,_,_,_=funnel(D,S,q,p); assert (0,1) not in set(zip(A.tolist(),B.tolist()))
def test_domain_threshold_excludes_offtopic():
    D,S,q=world(False); D=np.vstack([D,-q]); S=S+[[(1,.9)]]; A,B,_,_,_=funnel(D,S,q,Params(dom_pct=10,dom_floor=0,band_w=50,vac_pct=100)); assert len(D)-1 not in set(A)|set(B)
def test_max_use_and_determinism():
    D,S,q=world(False); p=Params(dom_pct=0,dom_floor=-1,band_w=5,vac_pct=100,lexical=False,max_use=2); x,_=voids(D,S,q,p,20); y,_=voids(D,S,q,p,20)
    from collections import Counter; c=Counter(i for v in x for i in (v['a'],v['b'])); assert x==y and max(c.values())<=2
def test_stop_tokens(): assert stop_tokens([[(7,1.),(i+10,.5)] for i in range(20)])=={7}
