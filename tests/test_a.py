import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'lab'))
import numpy as np, pairs_a as p, score_a as s
def test_auc(): assert s.auc([1,1,0,0],[4,3,2,1])==1 and s.auc([1,0],[1,1])==.5 and s.auc([1,0],[0,1])==0
def test_norm_and_grams(): assert 'large language model' in p.grams('Large Language Models are',3) and p.norm('analysis')=='analysis'
def test_pairs_never_met_before_cut_and_label_is_after():
    r=np.random.default_rng(0); occ=[('2026-01-01',str(i),sorted(set(r.integers(0,12,3).tolist()))) for i in range(400)]+[('2026-02-01',f'x{i}',[12+i%2,i%12]) for i in range(80)]+[('2026-11-05','y',[12,13])]
    b,c=p.make(occ,14,'2026-11-01','9999',0,1,npos=1,nneg=0 or 1,mindf=15)
    met={(i,j) for d,_,v in occ if d<'2026-11-01' for i in v for j in v}
    assert c['pairs']>=1 and all((x['a'],x['b']) not in met for q in b for x in q)
def test_prompts_do_not_carry_labels():
    k=next(iter(s.P)); b=s.P[k]['test'][0]; f=[{**x,'y':1-x['y']} for x in b]; assert s.prompt('skill',k,b)==s.prompt('skill',k,f) and '2026-11' not in s.prompt('plain',k,b)
