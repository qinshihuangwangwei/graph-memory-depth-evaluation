from pathlib import Path
import json,hashlib,sys,time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from scipy.sparse.csgraph import breadth_first_order
from sklearn.feature_extraction.text import CountVectorizer
sys.path.insert(0,'revision_work/NC_integrated/analysis')
from collect import expected_rr
from replay import credit
from exp4_hetero_agent_audit.matching import standardize_features_over_pool as standard
def read():
 p=Path('longmemeval_s_cleaned.json')
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
 with p.open(encoding='utf8') as f:
    b=''
    while True:
        b=b.lstrip(' \n\t\r,[')
        if b.startswith(']'):break
        try:a,k=json.JSONDecoder().raw_decode(b)
        except ValueError:
            s=f.read(1000000)
            assert s
            b+=s
            continue
        yield a
        b=b[k:]
def study(a):
 ids=a['haystack_session_ids']
 docs=[' '.join(m['content'] for m in ss) for ss in a['haystack_sessions']]
 n=len(ids)
 assert n==len(docs)==len(a['haystack_dates'])
 dates=a['haystack_dates']
 ans=a['answer_session_ids']
 row=dict(q=a['question_id'],typ=a['question_type'],n=n,dupID=n-len(set(ids)),dupText=n-len(set(docs)),future=sum(d>a['question_date'] for d in dates),unsorted=dates!=sorted(dates),k=len(ans))
 if row['q'].endswith('_abs'):return dict(row,status='abstention')
 if not ans or not set(ans)<=set(ids) or row['dupID']:return dict(row,status='invalid')
 ev=[ids.index(s) for s in ans]
 cv=CountVectorizer(stop_words='english',dtype=float)
 X=cv.fit_transform(docs)
 seed=cv.transform([a['question']]).toarray()[0]*(np.log((1+n)/(1+(X>0).sum(0).A1))+1)
 seed=seed/(seed.sum() or 1)
 d=X.sum(1).A1
 c=X.sum(0).A1
 p=X@(seed/c)
 u=X.T@(p/np.maximum(1,d))
 v=X@(u/c)
 deg=np.r_[d,c]
 g=np.r_[.85*p+.85**3*v,.85**2*u]
 tau=np.median(d[d>0])
 methods={'G':g,'One':np.r_[.85*p,np.zeros(len(c))],'Rec':g/(deg+tau)}
 rr={k:expected_rr(y[:n],ev) for k,y in methods.items()}
 for k,y in methods.items():
    if k!='One':rr[k+'mix']=expected_rr(y,ev)
 neg=np.setdiff1d(np.arange(n),ev)
 t=ev[0]
 # BFS from the term seed set, using sparse boolean incidence.
 dist=np.full(n,-1)
 term=seed>0
 for r in range(1,2*n+2,2):
    hit=(X@term>0)&(dist<0)
    if not hit.any():break
    dist[hit]=r
    term=X.T@hit>0
 f=standard(np.column_stack([np.log1p([len(s.split()) for s in docs]),np.log1p(n-np.arange(n)),np.log1p(X.getnnz(1)),np.log1p(d),np.where(dist<0,10,dist)]))
 z=standard(np.column_stack([rankdata(p),rankdata(v)]))
 df=f[t]-f[neg]
 dz=z[t]-z[neg]
 local=(abs(df).max(1)<=.45)&(dist[t]==dist[neg])
 walk=local&(abs(dz).max(1)<=.5)
 val={k:credit(y[t]-y[neg]) for k,y in methods.items()}
 val['OG']=val['One']-val['G']
 row.update(status='ok',zero=not bool(seed.sum()),rr=rr,unif={k:w.mean() for k,w in val.items()})
 for name,mask,cost in [('local',local,(df**2).sum(1)),('walk',walk,(df**2).sum(1)+(dz**2).sum(1))]:
    if mask.any():
        j=np.argmin(np.where(mask,cost,np.inf))
        row[name]=dict(count=int(mask.sum()),ref=int(neg[j]),idx=neg[mask].tolist(),**{k:[w[mask].min(),w[j],w[mask].max()] for k,w in val.items()},diff=val['OG'][mask].tolist())
 return row
if __name__=='__main__':
 start=time.time()
 rows=[study(a) for a in read()]
 assert len(set(x['q'] for x in rows))==len(rows)==500
 Path('long.json').write_text(json.dumps(rows))
 print('time',time.time()-start)
 for name in ['ok','abstention','invalid']:
    sub=[x for x in rows if x['status']==name]
    print(name,len(sub),[sum(x[k] for x in sub) for k in ['dupID','dupText','future','unsorted']])
 ok=[x for x in rows if 'rr' in x]
 print('zero',sum(x['zero'] for x in ok))
 for group in ['rr','local','walk']:
    sub=[x for x in ok if group in x]
    print(group,len(sub),sum(x[group].get('count',0) for x in sub))
    if sub:
        print({k:np.mean([x[group][k] for x in sub],axis=0) for k in (list(sub[0]['rr']) if group=='rr' else ['G','OG'])})
        print('Uniform OG',np.mean([x['unif']['OG'] for x in sub]))
