"""Blind judging. One shuffled list of corpus+held+future abstracts per topic (no dates, no groups); shuffled candidates (no arm names) plus planted controls."""
import json, random, zlib, re
import llm
from data import text
from topics import T
SYS='''You compare proposed research topics with a list of existing papers. For each proposal, decide which papers in the list, if any, already did it.

STRONG match: the paper's central contribution is the proposal. Same problem AND same central approach or angle. A group planning the proposal would read the paper and say "this has already been done", even if details, datasets or wording differ.
PARTIAL match: a clear part of the proposal is the paper's central contribution (same problem with a different approach, or the same approach on a neighbouring problem), but the group could still go ahead.
Sharing a field, a keyword, a technique or a general theme is NOT a match.
A vague proposal does not earn a strong match by being broad: if it could describe many different papers equally well, it matches none of them strongly.

Check every proposal against the whole list. Most proposals have no strong match; some have several. Judge every proposal on its own, and ignore writing style.

# Papers

'''
ASK='''Judge each proposal below.

{c}

End your reply with one JSON block covering every proposal id exactly once, and nothing after it. List at most 6 paper numbers per field, best first.
```json
[{{"id":"P1","strong":[],"partial":[12,40]}}]
```'''
REWRITE='''Rewrite each paper below as a proposal for work not yet done, as a researcher would pitch it before starting. Keep the same problem and the same central approach, so the paper would count as having done the proposal. Use your own words, name no results, and do not reuse the title's distinctive phrases or any system name.

{p}

End your reply with one JSON block and nothing after it, one entry per paper, in order:
```json
[{{"n":1,"topic":"<at most 15 words>","description":"<40 to 70 words: the problem, the specific approach or angle, and what doing it looks like>"}}]
```'''
def paper_list(s,topic):
    L=[dict(d,grp=g) for g in ('corpus','held','future') for d in s[g]]; random.Random(zlib.crc32(('list'+topic).encode())).shuffle(L); return L
def rewrites(topic,s,k=2,tag='ctl'):
    r=random.Random(zlib.crc32(('ctl'+topic).encode())); src=[('ctl_future',d) for d in r.sample(s['future'],k)]+[('ctl_corpus',d) for d in r.sample(s['corpus'],k)]
    t=llm.call(f'{tag}/{topic}','You are a careful research writer.',REWRITE.format(p='\n\n'.join(f'[{i+1}] {text(d)}' for i,(_,d) in enumerate(src))),'claude-sonnet-5-6','low'); j=llm.last_json(t); assert len(j)==len(src),topic
    return [dict(arm=a,topic=topic,seed=0,rank=i,src=d['id'],text=f"{c['topic']}. {c['description']}") for i,((a,d),c) in enumerate(zip(src,j))]
def pack(cands,seed,size=20):
    """Shuffle and cut into chunks; ids carry nothing about the arm."""
    c=list(cands); random.Random(seed).shuffle(c); n=max(1,-(-len(c)//size)); return [c[i::n] for i in range(n)]
def parse(txt,k,n):
    j=llm.last_json(txt)
    if not isinstance(j,list): return None
    d={x.get('id'):x for x in j if isinstance(x,dict)}
    if set(d)!={f'P{i+1}' for i in range(k)}: return None
    nums=lambda v:[int(x) for x in v or [] if str(x).isdigit() and 1<=int(x)<=n]
    return [dict(strong=nums(d[f'P{i+1}'].get('strong')),partial=nums(d[f'P{i+1}'].get('partial'))) for i in range(k)]
def judge_chunk(topic,s,chunk,ci,model,effort,tag):
    L=paper_list(s,topic); sysm=SYS+'\n\n'.join(f"[{i+1}] {d['title']}\n{d['abstract']}" for i,d in enumerate(L))
    body='\n\n'.join(f"P{i+1}. {c['text']}" for i,c in enumerate(chunk))
    for a in range(3):
        v=parse(llm.call(f'{tag}/{topic}_c{ci}'+(f'_r{a}' if a else ''),sysm,ASK.format(c=body)+(f'\n(Attempt {a+1}.)' if a else ''),model,effort),len(chunk),len(L))
        if v is not None: break
    else: raise RuntimeError(f'judge {topic} {ci}')
    out=[]
    for c,x in zip(chunk,v):
        st=[L[i-1] for i in x['strong']]; pa=[L[i-1] for i in x['partial']]
        out.append({**{k:c[k] for k in('arm','topic','seed','rank')},'text':c['text'],'src':c.get('src'),'strong':[[d['id'],d['grp']] for d in st],'partial':[[d['id'],d['grp']] for d in pa]})
    return out
def score(r):
    g={x for _,x in r['strong']}; return dict(covered='corpus' in g,future='future' in g,held='held' in g,true_hit='future' in g and 'corpus' not in g,held_hit='held' in g and 'corpus' not in g)
