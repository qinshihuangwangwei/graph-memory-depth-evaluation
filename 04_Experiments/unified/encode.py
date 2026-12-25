"""Only unlabeled text and model tensors are used. FP32 reference and GPU implementation."""
import sys,time,json,math,functools
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path.cwd()))
from exp4_hetero_agent_audit.embeddings import FrozenMiniLMEncoder
t=time.time()
dev='cuda' if torch.cuda.is_available() else 'cpu'
print('torch',torch.__version__,'device',dev,torch.cuda.get_device_name() if dev=='cuda' else '')
torch.backends.cuda.matmul.allow_tf32=False
enc=FrozenMiniLMEncoder(Path('.'),dict(zip(['config.json','vocab.txt','model.safetensors'],[
'5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f',
'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
'45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1'])),max_len=512,num_threads=4)
texts=json.loads(Path('neural_inputs.json').read_text(encoding='utf8'))['text']
tok=enc.tok
tok._wordpiece=functools.lru_cache(maxsize=160000)(tok._wordpiece)
def blocks(k,s):
    prefix=tok.encode('query: ' if k=='q' else 'passage: ')[0][:-1]
    ids=[x for w in tok._basic_tokenize(s) for x in tok._wordpiece(w)]
    assert len(prefix)==3
    for j in range(0,max(len(ids),1),508):
        part=ids[j:j+508]
        yield np.asarray(prefix+part+[tok.sep_id],dtype=np.int32),max(len(part),1)
@torch.inference_mode()
def run(batch):
    pad=np.zeros((len(batch),max(map(len,batch))),np.int64)
    for i,seq in enumerate(batch):pad[i,:len(seq)]=seq
    u=torch.tensor(pad,device=dev)
    mask=torch.arange(u.size(1),device=dev)[None,:]<torch.tensor(list(map(len,batch)),device=dev)[:,None]
    bias=(1-mask.float()[:,None,None,:])*(-1e4)
    x=enc.w_word[u]+enc.w_pos[:u.size(1)][None,:,:]+enc.w_tt[0]
    def ln(x,w,b):return F.layer_norm(x,(enc.hidden,),w,b,enc.eps)
    x=ln(x,enc.emb_ln_w,enc.emb_ln_b)
    for l in enc.layers:
        def linear(y,name):return F.linear(y,l[name+'_w'],l[name+'_b'])
        q,k,v=[linear(x,name).reshape(len(batch),u.size(1),enc.n_heads,enc.head_dim).transpose(1,2) for name in ('q','k','v')]
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=bias).transpose(1,2).reshape_as(x)
        x=ln(x+linear(y,'ao'),l['aln_w'],l['aln_b'])
        x=ln(x+linear(F.gelu(linear(x,'i')),'o'),l['oln_w'],l['oln_b'])
    return F.normalize((x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True),dim=1).cpu().numpy()
probe=[s for k,s in texts if k=='q'][:10]+[s[:220] for k,s in texts if k=='p'][:10]
ref,_=enc.encode([('query: ' if i<10 else 'passage: ')+s for i,s in enumerate(probe)])
for name in ['w_word','w_pos','w_tt','emb_ln_w','emb_ln_b']:setattr(enc,name,getattr(enc,name).to(dev))
enc.layers=[{k:v.to(dev) for k,v in l.items()} for l in enc.layers]
err=abs(run([next(blocks('q' if i<10 else 'p',s))[0] for i,s in enumerate(probe)])-ref).max()
print('20 CPU reference probes max coordinate difference',err,flush=True)
assert err<1e-4
z=np.zeros((len(texts),384),np.float64)
n=0
for start in range(0,len(texts),1000):
    a=[(i,u,w) for i in range(start,min(len(texts),start+1000)) for u,w in blocks(*texts[i])]
    a.sort(key=lambda r:len(r[1]))
    n+=len(a)
    for j in range(0,len(a),24):
        b=a[j:j+24]
        for (i,_,w),v in zip(b,run([r[1] for r in b])):z[i]+=w*v
    print('text',start+len(texts[start:start+1000]),'chunks',n,'seconds',round(time.time()-t,2),flush=True)
z/=np.linalg.norm(z,axis=1,keepdims=True)
assert np.isfinite(z).all()
np.save('neural_e5.npy',z)
print('encoded',z.shape,'peak',torch.cuda.max_memory_allocated() if dev=='cuda' else None)
