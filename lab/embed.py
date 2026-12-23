"""BGE-M3 dense (CLS, 1024-d, unit norm) and sparse (relu(linear(hidden)), max per token) vectors, as in FlagEmbedding."""
import numpy as np, torch, glob, os
SNAP=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f6*'))[0]
_m=None
def load():
    global _m
    if _m: return _m
    from transformers import AutoTokenizer, AutoModel
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(SNAP); mod=AutoModel.from_pretrained(SNAP,torch_dtype=torch.float16 if dev=='mps' else torch.float32).to(dev).eval()
    lin=torch.nn.Linear(1024,1); lin.load_state_dict(torch.load(f'{SNAP}/sparse_linear.pt',map_location='cpu',weights_only=True)); lin=lin.to(dev,mod.dtype)
    _m=(tok,mod,lin,dev); return _m
@torch.inference_mode()
def encode(texts,bs=32,maxlen=512,sparse=True,topk=40,log=None):
    tok,mod,lin,dev=load(); order=np.argsort([len(t) for t in texts]); D=np.zeros((len(texts),1024),np.float32); S=[None]*len(texts)
    special=set(tok.all_special_ids)
    for i in range(0,len(order),bs):
        ix=order[i:i+bs]; b=tok([texts[j] for j in ix],padding=True,truncation=True,max_length=maxlen,return_tensors='pt').to(dev)
        h=mod(**b).last_hidden_state; d=torch.nn.functional.normalize(h[:,0].float(),dim=-1).cpu().numpy(); D[ix]=d
        if sparse:
            w=torch.relu(lin(h)).squeeze(-1).float().cpu().numpy(); ids=b['input_ids'].cpu().numpy()
            for r,j in enumerate(ix):
                best={}
                for t,x in zip(ids[r],w[r]):
                    if t not in special and x>best.get(int(t),0): best[int(t)]=float(x)
                S[j]=sorted(best.items(),key=lambda kv:-kv[1])[:topk]
        if log and (i//bs)%50==0: print(log,i,len(order),flush=True)
    return D,S
