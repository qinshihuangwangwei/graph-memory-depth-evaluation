"""Build numeric session indices. The input text and E5 vectors remain private."""
from pathlib import Path
import json,numpy as np,time,sys
from sklearn.feature_extraction.text import CountVectorizer
from scipy.special import softmax
from scipy.stats import rankdata
t=time.time()
O=Path(__file__).resolve().parent/'data'
O.mkdir(exist_ok=True)
d=json.loads(Path('neural_inputs.json').read_text(encoding='utf8'))
vec=np.load('neural_e5.npy')
assert len(d['text'])==len(vec) and np.allclose(np.linalg.norm(vec,axis=1),1)
pr=np.random.default_rng(20261221).normal(size=(384,16))
def standard(x):
    return (x-x.mean(0))/np.where(x.std(0)>1e-12,x.std(0),1.)
def space(docs):
    st=[d['text'][i][1] for i in docs]
    cv=CountVectorizer(token_pattern=r'(?u)\b\w+\b')
    X=cv.fit_transform(st).tocsr()
    n=len(st)
    df=(X>0).sum(0).A1
    l=X.sum(1).A1
    b=X.tocoo()
    b.data=(b.data*2.2/(b.data+1.2*(.25+.75*l[b.row]/l.mean())))*np.log((n+1)/(df+.5))[b.col]
    V=vec[docs]
    S=V@V.T
    np.fill_diagonal(S,-np.inf)
    assert n>4
    knn=np.argsort(-S,axis=1,kind='stable')[:,:4]
    sem=np.zeros((n,n))
    sem[np.arange(n)[:,None],knn]=1
    u=np.eye(n,k=1)
    links=np.maximum(sem,u+u.T)
    return cv,b.tocsr(),V,knn,sem.sum(0),links/links.sum(1,keepdims=True)
for ds in ('LC','LM','LT'):
    rs=[r for r in d['rows'] if r['ds']==ds]
    N=max(len(r['docs']) for r in rs);m=len(rs)
    z={k:np.zeros((m,N)) for k in ['e5','bm','w1','w3','y']}
    z.update(n=np.zeros(m,int),query=np.zeros((m,16)),local=np.zeros((m,N,4)),knn=np.zeros((m,N,4),np.int16))
    z.update({k:np.array([r[k] for r in rs]) for k in ['uid','group','late']})
    last=None
    for i,r in enumerate(rs):
        if r['docs']!=last:
            cv,b,V,knn,indeg,P=space(r['docs'])
            last=r['docs']
        n=len(last)
        y=r['y']; q=vec[r['q']]
        z['n'][i]=n
        z['query'][i]=q@pr
        z['y'][i,y]=1
        z['e5'][i,:n]=s=V@q
        z['bm'][i,:n]=(b@cv.transform([d['text'][r['q']][1]]).T).toarray().ravel()
        z['knn'][i,:n]=knn
        z['local'][i,:n]=standard(np.column_stack([np.log1p([len(d['text'][k][1].split()) for k in last]),
                                                np.log1p(r['count']),np.arange(n),np.log1p(indeg)]))
        z['w1'][i,:n]=w=softmax(s/.05)@P
        z['w3'][i,:n]=w@P@P
    assert np.isfinite(z['bm']).all()
    print(ds,m,N,z['n'].min(),z['n'].mean(),z['y'].sum(),time.time()-t,flush=True)
    np.savez_compressed(O/(ds+'.npz'),**z)
