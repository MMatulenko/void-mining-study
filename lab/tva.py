"""Topological Void Analysis (Pan 2026, arXiv:2607.00005), re-implemented from the paper.
C1 domain cohesion, C2 calibrated marginality band, C3 shared top-5 sparse token, C4 vacancy at the SLERP midpoint.
The paper withholds the ranking functional H and every threshold; they are explicit parameters here (Params), tuned on dev topics only."""
from dataclasses import dataclass, asdict
import numpy as np
from collections import Counter
@dataclass(frozen=True)
class Params:
    dom_pct: float=30      # C1: tau_domain = this percentile of cos(doc,target), floored
    dom_floor: float=0.30
    band_c: float=0.0      # C2: band centre = mode + band_c*sd of pairwise cos among cohesive docs
    band_w: float=1.0      # C2: half width in sd
    vac_pct: float=50      # C4: theta_v = this percentile of max-neighbour cos over candidate midpoints
    w_rel: float=1.0       # H: relevance of midpoint to target
    w_marg: float=1.0      # H: marginality reward
    w_vac: float=1.0       # H: emptiness reward
    red: float=0.5         # H: redundancy penalty against already selected midpoints
    max_use: int=3         # a document may anchor at most this many selected voids
    lexical: bool=True     # C3 on/off
def stop_tokens(S,frac=0.15):
    c=Counter(t for s in S for t in {x for x,_ in s[:5]}); n=len(S); return {t for t,k in c.items() if k/n>frac}
def _z(x): s=x.std(); return (x-x.mean())/(s if s>0 else 1)
def funnel(D,S,q,p:Params):
    """Return candidate pairs passing C1..C4 plus their features and the counts at each stage."""
    n=len(D); rel=D@q; tau=max(np.percentile(rel,p.dom_pct),p.dom_floor); C=np.where(rel>tau)[0]
    G=D[C]@D[C].T; a,b=np.triu_indices(len(C),1); cos=G[a,b]; counts={'docs':n,'C1_docs':len(C),'pairs':len(a)}
    h,e=np.histogram(cos,bins=60); k=np.convolve(h,np.ones(5)/5,'same').argmax(); mode=(e[k]+e[k+1])/2; sd=cos.std()
    lo,hi=mode+(p.band_c-p.band_w)*sd,mode+(p.band_c+p.band_w)*sd; m=(cos>=lo)&(cos<=hi); a,b,cos=a[m],b[m],cos[m]; counts['C2']=len(a)
    if p.lexical:
        st=stop_tokens(S); T=[{t for t,_ in S[i][:5]}-st for i in C]; m=np.array([bool(T[i]&T[j]) for i,j in zip(a,b)],bool) if len(a) else np.zeros(0,bool)
        a,b,cos=a[m],b[m],cos[m]
    counts['C3']=len(a); A,B=C[a],C[b]
    if not len(A): return A,B,{},counts,(lo,hi,tau)
    M=D[A]+D[B]; M/=np.linalg.norm(M,axis=1,keepdims=True); N=M@D.T; N[np.arange(len(A)),A]=-1; N[np.arange(len(A)),B]=-1; occ=N.max(1)
    th=np.percentile(occ,p.vac_pct); m=occ<=th; A,B,cos,occ,M=A[m],B[m],cos[m],occ[m],M[m]; counts['C4']=len(A)
    return A,B,dict(cos=cos,occ=occ,rel=M@q,M=M,mid=(lo+hi)/2,half=(hi-lo)/2),counts,(lo,hi,tau)
def voids(D,S,q,p:Params=Params(),k=20):
    A,B,f,counts,th=funnel(D,S,q,p)
    if not len(A): return [],counts
    marg=1-((f['cos']-f['mid'])/f['half'])**2
    H=p.w_rel*_z(f['rel'])+p.w_marg*_z(marg)-p.w_vac*_z(f['occ']); sel=[]; use=Counter(); pen=np.zeros(len(A)); live=np.ones(len(A),bool); sd=f['M'].std()
    while len(sel)<k and live.any():
        s=np.where(live,H-pen,-1e9); i=int(s.argmax()); live[i]=False
        if use[A[i]]>=p.max_use or use[B[i]]>=p.max_use: continue
        sel.append(dict(a=int(A[i]),b=int(B[i]),cos=float(f['cos'][i]),occ=float(f['occ'][i]),rel=float(f['rel'][i]),score=float(s[i]))); use[A[i]]+=1; use[B[i]]+=1
        pen=np.maximum(pen,p.red*np.clip((f['M']@f['M'][i]-0.7)/0.3,0,1)*4)
    return sel,counts
