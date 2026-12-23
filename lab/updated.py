"""arXiv returns the latest abstract, not the first one. Fetch 'updated' for every pre-cutoff topic paper so revised-after-cutoff ones can be dropped."""
import json, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET, re
from data import ROOT; from topics import T, load, members, CUT
f=ROOT/'data/updated.json'; U=json.loads(f.read_text()) if f.exists() else {}
R=load(); need=sorted({m['id'] for n in T for m in members(R,n) if m['date']<CUT}-set(U)); print('need',len(need),flush=True); A='{http://www.w3.org/2005/Atom}'
for i in range(0,len(need),300):
    ids=need[i:i+300]
    for k in range(6):
        time.sleep(3.2+5*k)
        try:
            u='https://export.arxiv.org/api/query?'+urllib.parse.urlencode(dict(id_list=','.join(ids),max_results=len(ids)))
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'python-urllib research script'}),timeout=90) as r: x=ET.fromstring(r.read())
            got={re.sub(r'v\d+$','',e.find(A+'id').text.rsplit('/abs/',1)[-1]):e.find(A+'updated').text[:10] for e in x.findall(A+'entry')}
            if got: break
        except Exception as e: print('retry',repr(e)[:80],flush=True)
    U.update(got); f.write_text(json.dumps(U)); print(i+len(ids),len(got),flush=True)
print('UPDATED DONE',sum(v>=CUT for v in U.values()),'revised after cutoff of',len(U),flush=True)
