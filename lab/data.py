"""Splits. Deterministic: seed = topic name."""
import json, random, pathlib, zlib, sys
from topics import T, load, members, CUT, CUT_B
ROOT=pathlib.Path(__file__).resolve().parents[1]
N_CORPUS,N_HELD,N_FUT=140,60,90
def split(ms,cut,seed,end='9999',n_corpus=N_CORPUS,n_held=N_HELD,n_fut=N_FUT):
    r=random.Random(zlib.crc32(seed.encode())); pre=[m for m in ms if m['date']<cut and m.get('updated',m['date'])<cut]; post=[m for m in ms if cut<=m['date']<end]
    r.shuffle(pre); r.shuffle(post); nc=min(n_corpus,int(len(pre)*0.75)); c=pre[:nc]
    return dict(corpus=c,held=pre[nc:nc+n_held],future=post[:n_fut],rest=[m['id'] for m in pre[nc+n_held:]],n_pre=len(pre),n_post=len(post))
def text(d): return d['title']+'. '+d['abstract']
if __name__=='__main__':
    R=load(); out={}; U=json.loads((ROOT/'data/updated.json').read_text())
    for m in R: m['updated']=U.get(m['id'],m['date'])
    for n in T:
        ms=members(R,n); s=split(ms,CUT_B,n); out[n]=s
        s['dev']=split(ms,'2026-04-01',n+'dev',end=CUT_B); print(f"{n:20s} pre {s['n_pre']:4d} post {s['n_post']:4d}  corpus {len(s['corpus'])} held {len(s['held'])} future {len(s['future'])}")
    (ROOT/'data/splits.json').write_text(json.dumps(out))
