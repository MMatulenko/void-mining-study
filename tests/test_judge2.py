import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'lab'))
import judge2
def r(strong=(),partial=()): return dict(strong=[['x',g] for g in strong],partial=[['y',g] for g in partial])
def test_hit_needs_later_and_vacancy():
    o=judge2.outcome; assert o(r(['later']),False)['hit'] and not o(r(['later','corpus']),False)['hit'] and not o(r(['later','field']),False)['hit']
def test_partial_rule():
    o=judge2.outcome; assert not o(r(partial=['later']),False)['hit'] and o(r(partial=['later']),True)['hit'] and not o(r(partial=['later']),True)['hit_strong']
def test_partial_corpus_does_not_block_hit(): assert judge2.outcome(r(['later'],['corpus']),False)['hit'] and judge2.outcome(r(['later'],['corpus']),False)['partly_covered']
def test_known(): o=judge2.outcome(r(['field']),False); assert o['known'] and not o['covered'] and not o['hit']
def test_rubric_kept(): assert 'STRONG match' in judge2.SYS and 'Most proposals have no strong match' in judge2.SYS and '# Papers' not in judge2.SYS
def test_void_hit_needs_no_corpus_match_of_any_kind():
    o=judge2.outcome; assert o(r(partial=['later']),True)['void_hit'] and not o(r(['later'],['corpus']),True)['void_hit'] and not o(r(['later','field']),True)['void_hit']
