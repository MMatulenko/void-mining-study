import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).parents[1]/'lab'))
from agree import kappa
def test_kappa_perfect(): assert kappa([1,0,1,0],[1,0,1,0])==(1.0,1.0)
def test_kappa_chance():
    po,k=kappa([1,1,0,0],[1,0,1,0]); assert po==0.5 and abs(k)<1e-9
def test_kappa_constant(): assert kappa([1,1,1],[1,1,1])==(1.0,1.0)
