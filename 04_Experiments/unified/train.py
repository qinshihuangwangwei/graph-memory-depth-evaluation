"""Train a tied neural Bellman-Ford session retriever. All fits are LoCoMo-only."""
import torch,copy,time,json,csv,sys,hashlib
from torch import nn
from pathlib import Path
import numpy as np
from scipy.special import softmax
from safetensors.torch import save_file,load_file
O=Path(__file__).resolve().parent/'data'
S=(211,307,401)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
def inputs(d):
    n=d['n']
    mask=np.arange(d['e5'].shape[1])[None,:]<n[:,None]
    B,N=mask.shape
    x=np.zeros((B,N,2),np.float32)
    A=np.zeros((B,3,N,N),np.float32)
    for i,m in enumerate(n):
        t=d['e5'][i,:m]
        x[i,:m,0]=(t-t.mean())/max(t.std(),1e-10)
        x[i,:m,1]=m*softmax(t/.05)
        # State at source j is delivered to destination k.
        A[i,0,d['knn'][i,:m],np.arange(m)[:,None]]=.25
        a=np.arange(m-1)
        A[i,1,a+1,a]=1.
        A[i,2,a,a+1]=1.
    return tuple(torch.tensor(v,dtype=torch.float32) for v in (x,d['query'],A,mask))
class SessionNBF(nn.Module):
    def __init__(self,h=32):
        super().__init__()
        self.b=nn.Linear(2,h)
        self.query=nn.Linear(16,h)
        self.rel=nn.Linear(16,3*h)
        self.cell=nn.Linear(3*h,h)
        self.norm=nn.LayerNorm(h)
        self.out=nn.Linear(h,1)
    def forward(self,x,q,A,mask,delete=False):
        b=torch.tanh(self.b(x)+self.query(q)[:,None]*x[:,:,1:])
        r=torch.sigmoid(self.rel(q)).reshape(q.shape[0],3,1,-1)
        h=b
        def read(h):return (x[:,:,0]+self.out(h).squeeze(-1)).masked_fill(mask==0,-1e8)
        res=[read(h)]
        for j in range(3):
            msg=0*h if delete else ((A@h[:,None])*r).sum(1)
            h=self.norm(torch.tanh(self.cell(torch.cat((b,h,msg),-1))))
            if j!=1:res.append(read(h))
        return torch.stack(res,1)
def loss(s,y):
    return -(s[:,1:].log_softmax(-1)*(y/y.sum(1,keepdim=True))[:,None,:]).sum(-1).mean()
def select(xs,i):return tuple(x[i] for x in xs)
def fit(fold,seed,train,val,d,log):
    key=seed+1000*fold
    torch.manual_seed(key)
    gen=np.random.default_rng(key)
    model=SessionNBF()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    xt=inputs({k:v[train] for k,v in d.items()})
    xv=inputs({k:v[val] for k,v in d.items()})
    yt=torch.tensor(d['y'][train],dtype=torch.float32)
    yv=torch.tensor(d['y'][val],dtype=torch.float32)
    best=float('inf')
    for epoch in range(1,31):
        model.train()
        idx=gen.permutation(len(train))
        tot=0.
        for j in range(0,len(train),64):
            i=idx[j:j+64]
            opt.zero_grad()
            l=loss(model(*select(xt,i)),yt[i])
            l.backward()
            opt.step()
            tot+=l.item()*len(i)
        model.eval()
        with torch.no_grad():score=loss(model(*xv),yv).item()
        log.append([fold,seed,epoch,tot/len(train),score])
        if score<best:
            best=score
            weights=copy.deepcopy(model.state_dict())
            be=epoch
    save_file(weights,str(O/f'f{fold}_s{seed}.safetensors'))
    print('fit',fold,seed,be,best,round(time.time()-T,2),flush=True)
    return be
@torch.no_grad()
def predict(model,x):
    outs=[]
    for j in range(0,len(x[0]),64):
        xs=select(x,slice(j,j+64))
        h=model(*xs)
        none=model(*xs,delete=True)
        y=torch.cat((h,none[:,1:]),dim=1).double()
        m=xs[-1].double()[:,None,:]
        w=m.sum(2,keepdim=True)
        y=(y-(y*m).sum(2,keepdim=True)/w)*m
        v=((y*y).sum(2,keepdim=True)/w).sqrt().clamp(min=1e-10)
        outs.append((y/v).cpu().numpy())
    return np.concatenate(outs)
def read(ds):return dict(np.load(O/(ds+'.npz'),allow_pickle=False))
if __name__=='__main__':
    T=time.time()
    print('torch',torch.__version__,'parameters',sum(v.numel() for v in SessionNBF().parameters()),flush=True)
    d=read('LC')
    groups=np.array_split(np.unique(d['group']),5)
    log=[];splits=[]
    for k in range(5):
        test=groups[k];val=groups[(k+1)%5]
        train=np.setdiff1d(np.unique(d['group']),np.r_[test,val])
        a,b,c=[np.flatnonzero(np.isin(d['group'],s)) for s in (train,val,test)]
        assert np.array_equal(np.sort(np.r_[a,b,c]),np.arange(len(d['uid'])))
        row=dict(fold=k,train=train.tolist(),validation=val.tolist(),test=test.tolist(),sizes=list(map(len,(a,b,c))),best=[])
        if '--predict' not in sys.argv:
            for seed in S:row['best'].append(fit(k,seed,a,b,d,log))
        splits.append(row)
    if log:
        with (O/'curves.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['fold','seed','epoch','train','validation']);w.writerows(log)
        (O/'splits.json').write_text(json.dumps(splits,indent=2))
    for ds in ['LC','LM','LT']:
        d=read(ds)
        x=inputs(d)
        pred=np.full((3,1 if ds=='LC' else 5,len(d['n']),5,d['e5'].shape[1]),np.nan)
        for k in range(5):
            ix=np.flatnonzero(np.isin(d['group'],groups[k])) if ds=='LC' else np.arange(len(d['n']))
            for h,s in enumerate(S):
                model=SessionNBF()
                model.load_state_dict(load_file(str(O/f'f{k}_s{s}.safetensors')))
                model.eval()
                pred[h,0 if ds=='LC' else k,ix]=predict(model,select(x,ix))
        assert np.isfinite(pred).all()
        path=O/f'pred_{ds}.npz'
        if '--predict' in sys.argv:
            error=np.max(abs(pred-np.load(path)['scores']))
            print(ds,'prediction replay max error',error,flush=True)
            assert error<1e-6
        else:np.savez_compressed(path,scores=pred)
        print(ds,pred.shape,round(time.time()-T,3),flush=True)
