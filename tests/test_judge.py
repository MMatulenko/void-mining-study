import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'lab'))
import judge, llm, generate
def test_last_json_takes_final_block(): assert llm.last_json('x ```json\n[1]\n``` y ```json\n[{"id":"P1"}]\n```')==[{'id':'P1'}]
def test_last_json_none(): assert llm.last_json('no json here') is None
def test_parse_requires_every_id(): assert judge.parse('```json\n[{"id":"P1","strong":[1],"partial":[]}]\n```',2,5) is None
def test_parse_drops_out_of_range(): assert judge.parse('```json\n[{"id":"P1","strong":[1,99,0],"partial":["2"]}]\n```',1,5)==[dict(strong=[1],partial=[2])]
def test_true_hit_needs_vacancy():
    assert judge.score(dict(strong=[['a','future']]))['true_hit'] and not judge.score(dict(strong=[['a','future'],['b','corpus']]))['true_hit'] and not judge.score(dict(strong=[['a','held']]))['true_hit']
def test_pack_keeps_all_once():
    c=[dict(i=i) for i in range(53)]; p=judge.pack(c,1); assert sorted(x['i'] for q in p for x in q)==list(range(53)) and max(map(len,p))<=20
def test_list_has_no_group_or_date_in_prompt():
    s={g:[dict(id=f'{g}{i}',title=f'T{i}',abstract='x',date='2026-11-05',cats=[]) for i in range(3)] for g in('corpus','held','future')}; L=judge.paper_list(s,'fuzzing'); t='\n\n'.join(f"[{i+1}] {d['title']}\n{d['abstract']}" for i,d in enumerate(L)); assert '2026' not in t and 'future' not in t and len({d['grp'] for d in L[:9]})==3
def test_generation_parse_needs_five(): assert generate.parse('```json\n{"final":[{"topic":"a","description":"b"}]}\n```') is None
def test_arms_share_anchor_and_output():
    s=dict(corpus=[dict(title=f't{i}',abstract='a') for i in range(30)]); vs=generate.random_pairs(30,'fuzzing',0); assert len({(v['a'],v['b']) for v in vs})==20
    for arm in('SKILL','PLAIN','TVA','RANDOM','HYBRID'):
        y,u=generate.prompt(arm,'fuzzing',s,vs); assert generate.anchor('fuzzing') in u and generate.out(arm) in u and generate.FINAL in u and ('# Corpus' in y)==(arm in('SKILL','PLAIN','HYBRID'))
    assert generate.prompt('TVA','fuzzing',s,vs)==generate.prompt('RANDOM','fuzzing',s,vs)
def test_unfenced_json_returns_whole_reply(): assert llm.last_json('Reasoning [1]. [{"id":"P1","strong":[3],"partial":[7, 9]}] done')==[{"id":"P1","strong":[3],"partial":[7,9]}]
def test_matched_random_same_reuse():
    from collections import Counter
    vs=[dict(a=0,b=i) for i in (1,2,3)]+[dict(a=i,b=i+1) for i in range(4,38,2)]; m=generate.matched_random(vs,range(60),'x',0); u=lambda v:sorted(Counter(x for p in v for x in(p['a'],p['b'])).values())
    assert u(m)==u(vs) and len({(p['a'],p['b']) for p in m})==len(vs)
def test_closed_sees_no_corpus():
    y,u=generate.prompt('CLOSED','fuzzing',dict(corpus=[dict(title='SECRET',abstract='a')])); assert 'SECRET' not in y+u and generate.anchor('fuzzing') in u
