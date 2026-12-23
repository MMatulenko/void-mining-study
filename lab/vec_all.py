"""Dense BGE-M3 vectors (first 320 tokens) for every downloaded paper, for retrieval in judging. Resumable: data/vec_all/<n>.npz chunks."""
import json, numpy as np, pathlib
from data import ROOT, text; from topics import load
import embed
R=sorted(load(),key=lambda r:r['id']); out=ROOT/'data/vec_all'; out.mkdir(exist_ok=True); CH=4000
for c in range(0,len(R),CH):
    f=out/f'{c//CH:03d}.npz'
    if f.exists(): continue
    rs=R[c:c+CH]; D,_=embed.encode([text(r) for r in rs],bs=32,maxlen=320,sparse=False)
    np.savez(out/'tmp.npz',ids=np.array([r['id'] for r in rs]),D=D.astype(np.float16)); (out/'tmp.npz').rename(f); print(c+len(rs),len(R),flush=True)
print('VEC_ALL DONE',flush=True)
