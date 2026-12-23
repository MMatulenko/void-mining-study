"""Test B generation. Five arms, one model, one anchor sentence, one output form."""
import json, re, sys, random, zlib, pathlib, pickle
import numpy as np
from topics import T; from data import ROOT, text; import llm
SKILL=(ROOT/'data/SKILL_snapshot_2026-12-23.md').read_text(); BODY=SKILL.split('---',2)[2].split('## Harness addendum')[0].strip()
def section(a,b): return BODY[BODY.index(a):BODY.index(b)].strip()
# v2 of the skill (PLAN log 2026-12-23 v1 vs v2): direct pass + pair pass, one filter
SKILL2=(ROOT/'data/SKILL_v2_2026-12-23.md').read_text(); BODY2=SKILL2.split('---',2)[2].split('## Harness addendum')[0].strip()
STEP3=section('**Step 3','**Step 4'); STEP45=section('**Step 4','## Output format')
ROLE='You are a careful research analyst. Work only from what you are given in this conversation and your own knowledge. You have no tools.'
def anchor(topic): return f'Goal: find research topics on {T[topic][2]} that are missing from the material and that a research group in this field would find worth pursuing and publishing next.'
FINAL='''[{"rank":1,"topic":"<at most 15 words>","description":"<40 to 70 words: the problem, the specific approach or angle, and what doing it looks like>"}]'''
FINAL2='''[{"rank":1,"kind":"<next step or bridge>","topic":"<at most 15 words>","description":"<40 to 70 words: the problem, the specific approach or angle, and what doing it looks like>"}]'''
RULES='''Rank the final candidates best first; there must be exactly 5. Each description must be specific enough that a reader could tell whether a given paper already did it. Do not mention this method, the numbering of the material, or where the idea came from inside topic or description.'''
# The method's own step outputs are part of the reply, so that an arm really carries its steps out.
WORK=dict(SKILL='''{"inventory":["<concept>", "... 10 to 30 concepts (Step 1)"],
 "pairs":[{"a":"<concept>","b":"<concept>","bridge":"<shared element>","midpoint":"<topic>","covered_by":<number of the paper that already covers it, or null>}, "... every candidate pair you formed, at least 20 (Steps 2 and 3)"],
 "final":FINAL}''',
 PAIRS='''{"pairs":[{"pair":1,"midpoint":"<topic between A and B>","verdict":"<keep or drop>"}, "... all 20 pairs (Steps 4 and 5)"],
 "final":FINAL}''',
 HYBRID='''{"pairs":[{"pair":1,"midpoint":"<topic between A and B>","covered_by":<number of the corpus paper that already covers it, or null>,"verdict":"<keep or drop>"}, "... all 20 pairs (Steps 3, 4 and 5)"],
 "final":FINAL}''',
 SKILL2='''{"inventory":["<concept>", "... 10 to 30 concepts (Step 1)"],
 "direct":[{"topic":"<missing topic>","covered_by":<number of the paper that already covers it, or null>,"established":<true if already established elsewhere, else false>}, "... 5 to 8 topics (Steps 2 and 4)"],
 "pairs":[{"a":"<concept>","b":"<concept>","bridge":"<shared element>","midpoint":"<topic>","covered_by":<number of the paper that already covers it, or null>,"established":<true or false>}, "... every candidate pair you formed, at least 20 (Steps 3 and 4)"],
 "final":FINAL}''',
 NONE='{"final":FINAL}')
def out(arm):
    k=dict(TVA='PAIRS',RANDOM='PAIRS',PLAIN='NONE',CLOSED='NONE').get(arm,arm); return f"{RULES}\n\nYour whole reply is one JSON block:\n```json\n{WORK[k].replace('FINAL',FINAL2 if arm=='SKILL2' else FINAL)}\n```"
def docs(ds): return '\n\n'.join(f"[{i+1}] {d['title']}\n{d['abstract']}" for i,d in enumerate(ds))
def corpus_sys(ds): return f'{ROLE}\n\n# Corpus: {len(ds)} paper abstracts\n\n{docs(ds)}'
def pairs_block(ds,vs,geo):
    o=[]
    for i,v in enumerate(vs):
        a,b=ds[v['a']],ds[v['b']]; o.append(f"## Pair {i+1}\nA: {a['title']}\n{a['abstract']}\n\nB: {b['title']}\n{b['abstract']}")
    return '\n\n'.join(o)
INTRO_VOID='Below are 20 pairs of papers from a larger corpus on this subject. For each pair, the topic lying between A and B is a possible gap: a place where a missing topic may sit.'
def prompt(arm,topic,s,vs=None):
    a=anchor(topic); ds=s['corpus']; OUT=out(arm)
    if arm=='SKILL': return corpus_sys(ds), f'{a}\n\nApply the following method to the corpus. The goal above is your Step 0 anchor.\n\n<method>\n{BODY}\n</method>\n\nFor this run the output format below replaces the one in the method, and exactly 5 candidates are required.\n\n{OUT}'
    if arm=='SKILL2': return corpus_sys(ds), f'{a}\n\nApply the following method to the corpus. The goal above is your Step 0 anchor.\n\n<method>\n{BODY2}\n</method>\n\nFor this run the output format below replaces the one in the method, and exactly 5 candidates are required.\n\n{OUT}'
    if arm=='CLOSED': return ROLE, f'{a}\n\nThe material is a collection of recent paper abstracts on this subject, which you cannot see. Name the 5 most valuable topics likely to be missing from it.\n\n{OUT}'
    if arm=='PLAIN': return corpus_sys(ds), f'{a}\n\nRead the corpus and name the 5 most valuable missing topics.\n\n{OUT}'
    if arm in('TVA','RANDOM'): return ROLE, f'{a}\n\n{INTRO_VOID}\n\n{pairs_block(ds,vs,arm)}\n\nApply these steps of the method to the pairs.\n\n<method>\n{STEP45}\n</method>\n\n{OUT}'
    if arm=='HYBRID': return corpus_sys(ds), f'{a}\n\n{INTRO_VOID} The full corpus is the one you were given.\n\n{pairs_block(ds,vs,arm)}\n\nApply these steps of the method to the pairs.\n\n<method>\n{STEP3}\n\n{STEP45}\n</method>\n\n{OUT}'
def parse(txt):
    j=llm.last_json(txt); j=j.get('final') if isinstance(j,dict) else None
    if not isinstance(j,list) or len(j)!=5: return None
    return [dict(rank=i+1,topic=str(c['topic']).strip(),description=str(c['description']).strip(),**({'kind':str(c['kind']).strip()} if 'kind' in c else {})) for i,c in enumerate(j)]
def random_pairs(n,topic,seed,k=20):
    """Any 20 distinct pairs from range(n)."""
    r=random.Random(zlib.crc32(f'{topic}|rand|{seed}'.encode())); out=set()
    while len(out)<k: out.add(tuple(sorted(r.sample(range(n),2))))
    out=sorted(out); r.shuffle(out); return [dict(a=a,b=b) for a,b in out]
def matched_random(vs,pool,topic,seed):
    """Chance control: on-topic papers (pool = C1 docs), used exactly as often as in the TVA list, paired at random."""
    from collections import Counter
    r=random.Random(zlib.crc32(f'{topic}|mrand|{seed}'.encode())); use=sorted(Counter(x for v in vs for x in(v['a'],v['b'])).values(),reverse=True)
    for _ in range(10000):
        d=r.sample(list(pool),len(use)); slots=[x for x,u in zip(d,use) for _ in range(u)]; r.shuffle(slots); ps=[tuple(sorted(slots[i:i+2])) for i in range(0,len(slots),2)]
        if len(set(ps))==len(ps) and all(a!=b for a,b in ps): return [dict(a=int(a),b=int(b)) for a,b in ps]
    raise RuntimeError('no matched random list')
def run(arm,topic,seed,s,vs,model='claude-opus-5-6',effort='medium',tag='gen'):
    sysm,user=prompt(arm,topic,s,vs)
    for attempt in range(3):
        key=f'{tag}/{arm}/{topic}_s{seed}'+(f'_r{attempt}' if attempt else ''); u=user+(f'\n\n(Run {seed+1}.)' if seed or attempt else '')
        c=parse(llm.call(key,sysm,u,model,effort))
        if c: return dict(arm=arm,topic=topic,seed=seed,cands=c)
    raise RuntimeError(f'{arm} {topic} {seed}: no valid 5-item JSON')
