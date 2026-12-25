"""Transfer the trained session model to the existing 757 turn evaluations. Requires the private E5 cache."""
import time,sys,json,csv
from pathlib import Path
import numpy as np
from scipy.special import softmax
from train import SessionNBF,S,O,torch,load_file
from evaluate import credit,write
sys.path.insert(0,str(Path.cwd()))
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
@torch.no_grad()
def score(x,q,sem,k,s):
    m=SessionNBF()
    m.load_state_dict(load_file(str(O/f'f{k}_s{s}.safetensors')))
    m.eval()
    b=torch.tanh(m.b(x)+m.query(q)[:,None]*x[:,:,1:])
    r=torch.sigmoid(m.rel(q)).reshape(q.shape[0],3,1,-1)
    h=b
    res=[]
    for j in range(3):
        y=torch.sparse.mm(sem,h.transpose(0,1).reshape(len(sem),-1)).reshape(len(sem),len(q),-1).transpose(0,1)
        msg=y*r[:,0]
        msg[:,1:]+=h[:,:-1]*r[:,1]
        msg[:,:-1]+=h[:,1:]*r[:,2]
        h=m.norm(torch.tanh(m.cell(torch.cat((b,h,msg),-1))))
        if j!=1:
            v=(x[:,:,0]+m.out(h).squeeze(-1)).double()
            res.append(((v-v.mean(1,keepdim=True))/v.std(1,unbiased=False,keepdim=True)).numpy())
    return np.stack(res,1)
T=time.time()
d=load_locomo10_verified()
cache=np.load('e5.npz')
emb=dict(zip(cache['texts'].tolist(),cache['embeddings']))
pr=np.random.default_rng(20261221).normal(size=(384,16))
rows=list(csv.DictReader((O.parents[1]/'new/pairs.csv').open()))
pairs={key:{r['uid']:r for r in rows if r['scope']=='fixed' and r['design']==key} for key in ['G','H']}
assert set(pairs['G'])==set(pairs['H']) and len(pairs['G'])==757
fold={g:p['fold'] for p in json.loads((O/'splits.json').read_text()) for g in p['test']}
out=[]
for a,l in zip(d.signals,d.labels):
    k=fold[a.sample_id]
    V=np.stack([emb['passage: '+u.text_for_mode()] for u in a.utterances])
    A=V@V.T
    np.fill_diagonal(A,-np.inf)
    knn=np.argsort(-A,axis=1,kind='stable')[:,:4]
    W=np.zeros_like(A,dtype='float32')
    W[knn,np.arange(len(V))[:,None]]=.25
    sem=torch.tensor(W).to_sparse()
    ys=[y for y in l.qa_answerable if y.qa_uid in pairs['G']]
    queries=np.stack([emb['query: '+a.questions[y.qa_index].question_text] for y in ys])
    scores=queries@V.T
    x=torch.tensor(np.stack([(scores-scores.mean(1,keepdims=True))/scores.std(1,keepdims=True),len(V)*softmax(scores/.05,axis=1)],2),dtype=torch.float32)
    q=torch.tensor(queries@pr,dtype=torch.float32)
    pred=np.stack([score(x,q,sem,k,s) for s in S])
    for j,y in enumerate(ys):
        for choice in ['G','H']:
            p=pairs[choice][y.qa_uid]
            t,b=int(p['t']),int(p['b'])
            assert t==y.evidence_turn_indices[0] and b not in y.evidence_turn_indices
            gap=pred[:,j,:,t]-pred[:,j,:,b]
            v=credit(gap.mean(0))
            out.append(dict(uid=y.qa_uid,group=a.sample_id,t=t,b=b,design=choice,old=float(p['OG']),
                one=v[0],three=v[1],difference=v[0]-v[1],**{f'g{h+1}_{s}':gap[z,h] for z,s in enumerate(S) for h in [0,1]}))
    print(a.sample_id,len(ys),round(time.time()-T,3),flush=True)
assert len(out)==1514
write('turn',out)
for key in ['G','H']:
    z=[r for r in out if r['design']==key]
    print(key,{m:np.mean([r[m] for r in z]) for m in ['old','one','three','difference']})
