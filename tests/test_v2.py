import sys, pathlib, json; sys.path.insert(0,str(pathlib.Path(__file__).parents[1]/'lab'))
import generate as g
from v2 import winner
ROOT=pathlib.Path(__file__).parents[1]
def test_winner_rule():
    assert winner('better',0.02)=='v2'
    assert winner('better',0.06)=='v1'          # more hits but 5+ points more already-published ideas
    assert winner('same or better',-0.01)=='v2' # tie on hits, clearly fewer already-published
    assert winner('same or better',0.01)=='v1'
    assert winner('not settled',-0.5)=='v1' and winner('worse',-0.5)=='v1'
def test_skill2_prompt_uses_v2_and_keeps_frontmatter_out():
    sp=json.loads((ROOT/'data/splits.json').read_text()); s,u=g.prompt('SKILL2','causal',sp['causal'])
    assert 'Direct pass' in u and '"direct"' in u and '"kind"' in u and 'Harness addendum' not in u and 'description: Structured' not in u
    assert s==g.prompt('SKILL','causal',sp['causal'])[0]      # same corpus system prompt as v1
def test_v1_output_form_unchanged():
    o=g.out('SKILL'); assert '"kind"' not in o and '"direct"' not in o
def test_parse_keeps_kind_only_when_given():
    a=g.parse('```json\n{"final":[{"rank":i,"kind":"bridge","topic":"t","description":"d"} for i in []]}\n```')
    txt='```json\n'+json.dumps({'final':[{'rank':i,'kind':'bridge','topic':'t','description':'d'} for i in range(5)]})+'\n```'
    assert all(c['kind']=='bridge' for c in g.parse(txt))
    txt='```json\n'+json.dumps({'final':[{'rank':i,'topic':'t','description':'d'} for i in range(5)]})+'\n```'
    assert all('kind' not in c for c in g.parse(txt))
