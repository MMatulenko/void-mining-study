"""Fetch arXiv metadata, one connection, >=3 s between requests (arXiv API terms). Resumable per window."""
import sys, time, json, pathlib, urllib.request, urllib.parse, re
import xml.etree.ElementTree as ET
ROOT = pathlib.Path(__file__).resolve().parents[1]; RAW = ROOT/'data/raw'
CATS = ['cs.SE','cs.CR','cs.IR','cs.HC','q-bio.*','stat.ME','cs.DB','cs.DC','econ.*','cs.RO']
WINDOWS = [('202611010000','202611302359'),('202612010000','202612222359'),('202609010000','202610312359'),
           ('202607010000','202608312359'),('202605010000','202606302359'),('202603010000','202604302359'),
           ('202601010000','202602282359'),('202511010000','202512312359')]
NS={'a':'http://www.w3.org/2005/Atom','o':'http://a9.com/-/spec/opensearch/1.1/'}
PAGE=2000; last=0.0
def get(q,start):
    global last
    url='https://export.arxiv.org/api/query?'+urllib.parse.urlencode(dict(search_query=q,start=start,max_results=PAGE,sortBy='submittedDate',sortOrder='ascending'))
    for k in range(6):
        time.sleep(max(0,3.1-(time.time()-last)))
        try:
            last=time.time()
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'python-urllib research script'}),timeout=120) as r: b=r.read()
            root=ET.fromstring(b); total=int(root.find('o:totalResults',NS).text); es=root.findall('a:entry',NS)
            if es or start>=total: return total,es
        except Exception as e: print('retry',k,repr(e)[:120],flush=True)
        time.sleep(5*(k+1))
    raise SystemExit(f'gave up {q} {start}')
sq=lambda s: re.sub(r'\s+',' ',s or '').strip()
for cat in CATS:
    for lo,hi in WINDOWS:
        f=RAW/f"{cat.replace('.*','')}_{lo[:6]}_{hi[:6]}.jsonl"
        if f.exists(): continue
        q=f'cat:{cat} AND submittedDate:[{lo} TO {hi}]'; rows={}; start=0; total=1
        while start<total:
            total,es=get(q,start)
            for e in es:
                i=e.find('a:id',NS).text.rsplit('/abs/',1)[-1]
                rows[i]=dict(id=re.sub(r'v\d+$','',i),date=e.find('a:published',NS).text[:10],title=sq(e.find('a:title',NS).text),
                  abstract=sq(e.find('a:summary',NS).text),cats=[c.get('term') for c in e.findall('a:category',NS)])
            start+=len(es) if es else PAGE
        t=f.with_suffix('.tmp'); t.write_text(''.join(json.dumps(r)+'\n' for r in rows.values())); t.rename(f)
        print(cat,lo[:6],hi[:6],'total',total,'got',len(rows),flush=True)
print('DONE',flush=True)
