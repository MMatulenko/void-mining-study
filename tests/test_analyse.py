import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'lab'))
import numpy as np, analyse as a
def test_verdict_lines():
    assert a.verdict(.06,.01,.11,.2)[0]=='better' and a.verdict(0,-.04,.04,.2)[0]=='same or better' and a.verdict(-.02,-.04,-.01,.2)[0]=='worse' and a.verdict(0,-.08,.08,.2)[0]=='not settled'
def test_margin_shrinks_when_base_is_low(): assert abs(a.verdict(0,-.04,.04,.06)[1]-.02)<1e-9 and a.verdict(0,-.04,.04,.06)[0]=='not settled'
def test_bootstrap_recovers_planted_difference():
    r=np.random.default_rng(1); M=np.repeat(r.uniform(.1,.3,(24,1)),6,1); M[:,0]+=.1; d,(lo,hi)=a.diff(M,'SKILL','TVA'); assert abs(d-.1)<1e-9 and lo>0.09
def test_equal_arms_not_called_better():
    r=np.random.default_rng(2); n=0
    a.B=500
    for k in range(40):
        M=r.binomial(20,.2,(24,6))/20; d,(lo,hi)=a.diff(M,'SKILL','TVA'); n+=a.verdict(d,lo,hi,.2)[0]=='better'
    a.B=10000; assert n<=4
def test_diff_uses_paired_topics_only():
    M=np.full((4,6),.2); M[:,0]=.3; M[0,1]=np.nan; M[0,0]=.9; d,_=a.diff(M,'SKILL','TVA'); assert abs(d-.1)<1e-9
