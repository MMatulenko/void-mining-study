"""Headless Claude calls: no tools, no settings/skills/memory (--safe-mode), empty working folder, every raw reply kept, cached by key, hard cost cap."""
import json, subprocess, os, pathlib, hashlib, threading, re, time
from concurrent.futures import ThreadPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parents[1]; RUNS=ROOT/'runs'; CLEAN=pathlib.Path(os.environ.get('VOID_CLEAN','/private/tmp/claude-501/s/668176136303/scratchpad/clean')); CLEAN.mkdir(parents=True,exist_ok=True)
CLAUDE=os.path.expanduser('~/.local/bin/claude'); CAP=float(os.environ.get('VOID_CAP_USD','150')); _lock=threading.Lock()
class SafetyStop(RuntimeError): pass
def spent(): return sum(json.loads(l)['usd'] for l in open(RUNS/'ledger.jsonl')) if (RUNS/'ledger.jsonl').exists() else 0.0
def call(key,system,user,model,effort='medium',timeout=900,tries=3,cache=True):
    """cache=False sets DISABLE_PROMPT_CACHING: one-off prompts are then billed at the plain input price instead of the 1-hour cache-write price. Output is unaffected."""
    """key like 'gen/skill/fuzzing/s0'. Returns the text; the raw JSON goes to runs/<key>.json."""
    f=RUNS/f'{key}.json'; h=hashlib.sha256((system+'\0'+user+'\0'+model+effort).encode()).hexdigest()[:16]
    if f.exists():
        d=json.loads(f.read_text())
        if d['hash']==h: return d['text']
        raise RuntimeError(f'{key}: saved reply was made with a different prompt; choose a new key')
    if spent()>CAP: raise SystemExit(f'cost cap {CAP} reached')
    f.parent.mkdir(parents=True,exist_ok=True); sp=CLEAN/(hashlib.sha256(system.encode()).hexdigest()[:16]+'.txt'); sp.write_text(system); err=''
    wd=CLEAN/'wd'; wd.mkdir(exist_ok=True)
    for k in range(tries):
        t=time.time()
        try: p=subprocess.run([CLAUDE,'-p','--model',model,'--effort',effort,'--safe-mode','--tools','','--strict-mcp-config','--no-session-persistence','--system-prompt-file',str(sp),'--output-format','json'],input=user,capture_output=True,text=True,timeout=timeout,cwd=wd,env={**os.environ,**({} if cache else {'DISABLE_PROMPT_CACHING':'1'})})
        except subprocess.TimeoutExpired: err='timeout'; continue
        try: d=json.loads(p.stdout)
        except Exception: err=(p.stdout+p.stderr)[:400]; time.sleep(10*(k+1)); continue
        usd=d.get('total_cost_usd',0); stopped=d.get('stop_reason')=='refusal' or d.get('safety_stops',0)>0; ok=not stopped and not d.get('is_error') and d.get('stop_reason')=='end_turn' and d.get('result')
        with _lock: open(RUNS/'ledger.jsonl','a').write(json.dumps(dict(key=key,model=model,usd=usd,sec=round(time.time()-t,1),ok=bool(ok),stopped=stopped,out=d.get('usage',{}).get('output_tokens'),load=round(os.getloadavg()[0],1)))+'\n')
        if ok:
            f.write_text(json.dumps(dict(key=key,hash=h,model=model,effort=effort,text=d['result'],usage=d.get('usage'),usd=usd,models=list(d.get('modelUsage',{}))))); return d['result']
        if stopped: raise SafetyStop(f"{key}: {str(d.get('result'))[:300]}")   # never retried: fix the wording or count the cell as missing
        err=str(d)[:400]; time.sleep(10*(k+1))
    raise RuntimeError(f'{key}: {err}')
def last_json(text):
    """The last fenced JSON block, else the last balanced array/object."""
    b=re.findall(r'```(?:json)?\s*(.*?)```',text,re.S)
    for s in reversed(b):
        try: return json.loads(s)
        except Exception: pass
    best,pos,dec=None,0,json.JSONDecoder()   # unfenced: longest valid value, scanning forward
    while (m:=re.compile(r'[\[{]').search(text,pos)):
        try: v,n=dec.raw_decode(text,m.start())
        except Exception: pos=m.start()+1; continue
        if v and (best is None or n-m.start()>=best[0]): best=(n-m.start(),v)
        pos=n
    return best[1] if best else None
def pmap(fn,items,n=4):
    out=[]
    with ThreadPoolExecutor(n) as ex:
        fs=[ex.submit(fn,*i) for i in items]
        for f,i in zip(fs,items):
            try: out.append(f.result())
            except Exception as e: print('FAIL',i[:3],repr(e)[:200],flush=True); out.append(None)
    return out
