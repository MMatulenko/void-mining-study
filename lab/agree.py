"""Judge agreement on shared candidates. python lab/agree.py <stage> <judgeA> <judgeB>"""
import sys, json, collections
from data import ROOT
import judge2
KEYS=('hit','void_hit','hit_strong','partly_covered','known')
def kappa(a,b):
    n=len(a); assert n==len(b) and n
    po=sum(x==y for x,y in zip(a,b))/n; pa=sum(a)/n; pb=sum(b)/n; pe=pa*pb+(1-pa)*(1-pb)
    return po,(1.0 if pe==1 else (po-pe)/(1-pe))
def main(stage,ja,jb):
    load=lambda jt:{(r['arm'],r['topic'],r['seed'],r['rank']):judge2.outcome(r,True) for r in json.loads((ROOT/f'results/judged2_{stage}_{jt}.json').read_text()) if not r['arm'].startswith('ctl')}
    A,B=load(ja),load(jb); ks=sorted(set(A)&set(B)); out=dict(n=len(ks))
    print(f'{len(ks)} shared candidates ({ja} vs {jb})')
    for k in KEYS:
        a=[A[x][k] for x in ks]; b=[B[x][k] for x in ks]; po,kp=kappa(a,b)
        out[k]=dict(agree=po,kappa=kp,rate_a=sum(a)/len(ks),rate_b=sum(b)/len(ks)); print(f'  {k:15s} agree {po:.2f}  kappa {kp:.2f}  rate {ja} {sum(a)/len(ks):.2f} {jb} {sum(b)/len(ks):.2f}')
    arm=collections.defaultdict(lambda:[0,0,0]); 
    for x in ks: arm[x[0]][0]+=1; arm[x[0]][1]+=A[x]['hit']; arm[x[0]][2]+=B[x]['hit']
    out['hit_by_arm']={a:dict(n=v[0],**{ja:v[1]/v[0],jb:v[2]/v[0]}) for a,v in sorted(arm.items())}
    for a,v in sorted(arm.items()): print(f'  hit {a:7s} n={v[0]:3d}  {ja} {v[1]/v[0]:.2f}  {jb} {v[2]/v[0]:.2f}')
    (ROOT/f'results/agree_{stage}_{ja}_{jb}.json').write_text(json.dumps(out,indent=1)); return out
if __name__=='__main__': main(*sys.argv[1:4])
