"""Post-hoc attention controls. The W comparison is fixed by the previous stage."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from train import O,S,inputs,select,loss,predict,read,torch,nn,save_file,load_file,np,csv,sys,time,copy,json
import torch.nn.functional as F
dev='cuda' if torch.cuda.is_available() and '--cpu' not in sys.argv else 'cpu'
torch.backends.cuda.matmul.allow_tf32=False
def batch(d,hybrid):
    x,q,A,m=inputs(d)
    if hybrid:
        bm=d['bm'].copy()
        for i,n in enumerate(d['n']):
            w=bm[i,:n]
            w[:]=(w-w.mean())/max(w.std(),1e-10)
        x=torch.cat([x,torch.tensor(bm,dtype=torch.float32).unsqueeze(-1)],2)
    A=(A.sum(1)>0)|torch.eye(A.size(-1),dtype=torch.bool)[None]
    return tuple(y.to(dev) for y in (x,q,A,m))
class GAT(nn.Module):
    def __init__(self,hb):
        super().__init__()
        self.init=nn.Linear(2+int(hb),16)
        self.q=nn.Linear(16,16)
        self.source=nn.Linear(16,16,bias=False)
        self.dest=nn.Linear(16,16,bias=False)
        self.att=nn.Linear(16,1,bias=False)
        self.ln=nn.LayerNorm(16)
        self.read=nn.Linear(16,1)
    def forward(self,x,q,A,mask,delete=False):
        skip=x[:,:,0] if x.shape[2]==2 else .5*(x[:,:,0]+x[:,:,2])
        b=torch.tanh(self.init(x)+self.q(q)[:,None]*x[:,:,1:2])
        h=b
        def out(h):
            return (skip+self.read(h).squeeze(-1)).masked_fill(mask==0,-1e8)
        result=[out(h)]
        for j in range(3):
            s=self.source(h)
            if delete:
                y=s
            else:
                z=self.dest(h)[:,:,None,:]+s[:,None,:,:]
                e=self.att(F.leaky_relu(z,.2)).squeeze(-1)
                y=e.masked_fill(~A,float('-inf')).softmax(-1)@s
            h=self.ln(b+F.elu(y))
            if j!=1:result.append(out(h))
        return torch.stack(result,1)
def fit(hb,k,seed,x,y,tr,va,log,name):
    key=seed+k*1000
    torch.manual_seed(key)
    gen=np.random.default_rng(key)
    model=GAT(hb).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    best=float('inf')
    for j in range(1,31):
        ids=gen.permutation(tr)
        ls=[]
        for p in range(0,len(tr),64):
            ind=ids[p:p+64]
            opt.zero_grad()
            l=loss(model(*select(x,ind)),y[ind])
            l.backward()
            opt.step()
            ls.append(l.detach()*len(ind))
        with torch.no_grad():vl=loss(model(*select(x,va)),y[va]).item()
        log.append([name,k,seed,j,(sum(ls)/len(tr)).item(),vl])
        if vl<best:
            best=vl;be=j
            w=copy.deepcopy(model.state_dict())
    save_file({n:u.cpu() for n,u in w.items()},str(O/f'{name}_f{k}_s{seed}.safetensors'))
    print(name,k,seed,be,best,round(time.time()-T,2),flush=True)
if __name__=='__main__':
    T=time.time();log=[]
    print('device',dev,'torch',torch.__version__,flush=True)
    splits=json.loads((O/'splits.json').read_text())
    for hb,name in [(False,'attention'),(True,'hybrid')]:
        d=read('LC')
        x=batch(d,hb)
        y=torch.tensor(d['y'],device=dev,dtype=torch.float32)
        print(name,'parameters',sum(p.numel() for p in GAT(hb).parameters()),flush=True)
        if '--predict' not in sys.argv:
            for k,sp in enumerate(splits):
                tr,va=[np.flatnonzero(np.isin(d['group'],sp[f])) for f in ['train','validation']]
                for seed in S:fit(hb,k,seed,x,y,tr,va,log,name)
        for ds in ['LC','LM','LT']:
            d=read(ds);x=batch(d,hb)
            pred=np.full((3,1 if ds=='LC' else 5,len(d['n']),4,d['e5'].shape[1]),np.nan)
            for k,sp in enumerate(splits):
                idx=np.flatnonzero(np.isin(d['group'],sp['test'])) if ds=='LC' else np.arange(len(d['n']))
                for j,seed in enumerate(S):
                    model=GAT(hb).to(dev)
                    model.load_state_dict(load_file(str(O/f'{name}_f{k}_s{seed}.safetensors')))
                    model.eval()
                    pred[j,0 if ds=='LC' else k,idx]=predict(model,select(x,idx))[:,1:]
            assert np.isfinite(pred).all()
            archive=O/f'{name}_{ds}.npz'
            # Reduce each seed over transferred folds before archiving.
            out=pred.mean(1)
            if '--predict' in sys.argv:
                err=abs(np.load(archive)['scores']-out).max()
                print(ds,'max error',err)
                assert err<2e-4
            else:np.savez_compressed(archive,scores=out)
            print(name,ds,out.shape,time.time()-T,flush=True)
    if log:
        with (O/'curves_attention.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['name','fold','seed','epoch','train','validation']);w.writerows(log)
