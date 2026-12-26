"""Finite swap sensitivity on all retained WP pairs in Experiment 3. No fitted parameters."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import rankdata
from numba import njit
HERE=Path("revision_work/NC_integrated/analysis").resolve()
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'code'))
from ivrc_r9.operators import (build_cooccurrence_matrix, build_trace_vector, eligible_mask, walk_profile,
                               bfs_distances_from_trace,score_mechanism_p,score_sym_diff)
from ivrc_r9.gutenberg_extended_corpus import load_extended_gutenberg_tokens
from ivrc_r9.exp3_realtext_audit import _extract_prefix_vocab_stream
from ivrc_r9.exp3_extensions import load_locomo_conversations,_extract_locomo_prefix_stream

@njit(nogil=True)
def draw(u0,v0,w,o,a,b,factor,seed):
    # Start each independent draw from the observed graph; choose either undirected switch.
    np.random.seed(seed)
    u=u0.copy()
    v=v0.copy()
    n=len(o)
    m=len(u)
    adj=np.zeros((n,n),np.bool_)
    for i in range(m):
        adj[u[i],v[i]]=adj[v[i],u[i]]=True
    acc=0
    for k in range(m*factor):
        i=np.random.randint(m)
        j=np.random.randint(m)
        x,y=u[i],v[i]
        z,t=u[j],v[j]
        if x==z or x==t or y==z or y==t: continue
        if np.random.randint(2): z,t=t,z
        if adj[x,t] or adj[z,y]: continue
        adj[x,y]=adj[y,x]=adj[z,t]=adj[t,z]=False
        adj[x,t]=adj[t,x]=adj[z,y]=adj[y,z]=True
        v[i]=t
        u[j],v[j]=z,y
        acc+=1
    # Randomly permute the weight multiset, avoiding node-order dependence.
    weights=w.copy()
    np.random.shuffle(weights)
    deg=np.zeros(n)
    old=np.zeros(n)
    count=np.zeros(n,np.int64)
    ret=0
    for i in range(m):
        deg[u[i]]+=weights[i]
        deg[v[i]]+=weights[i]
        old[u0[i]]+=w[i]
        old[v0[i]]+=w[i]
        count[u0[i]]+=1
        count[v0[i]]+=1
        count[u[i]]-=1
        count[v[i]]-=1
        if adj[u0[i],v0[i]]: ret+=1
        assert u[i]!=v[i] and adj[u[i],v[i]]
    assert (count==0).all() and adj.sum()==2*m
    vec=o.copy()
    score=np.zeros(n)
    for hop in range(3):
        out=np.zeros(n)
        for i in range(m):
            out[u[i]]+=weights[i]*vec[v[i]]/deg[v[i]]
            out[v[i]]+=weights[i]*vec[u[i]]/deg[u[i]]
        vec=.85*out
        score+=vec
    return score

def win(d):
    return np.where(d>1e-12,1.,np.where(d< -1e-12,0.,.5))

def probe(job):
    items,t,h,w,expected,seed,M,N=job
    nodes,idx,W=build_cooccurrence_matrix(items,t,w,.9)
    o,last=build_trace_vector(items,t,nodes,idx,h,.8)
    mask=eligible_mask(nodes,last,t,h,h)
    a=idx[items[t]]
    e=np.flatnonzero(mask)
    assert mask[a]
    bfs=bfs_distances_from_trace(W,o)
    wp=walk_profile(W,o,L=3)
    f=np.column_stack((np.log1p(np.bincount(items[:t])[nodes]),np.log1p([t-last[k] for k in nodes]),
                       np.log1p((W>0).sum(1)),np.log1p(W.sum(1)),np.where(bfs>=0,bfs,10)))
    f=np.column_stack([f[e],rankdata(wp[e],axis=0)/(len(e)+1)])
    sd=f.std(0)
    z=(f-f.mean(0))/np.where(sd>np.array([1e-9]*5+[1e-12]*3),sd,1)
    diff=z-z[e==a]
    good=(abs(diff)<=np.array([.45,.35,.45,.25,.45,.5,.5,.5])).all(1)&(e!=a)&(bfs[e]==bfs[a])
    assert good.any()
    b=e[good][np.argmin(np.linalg.norm(diff[good],axis=1))]
    obs=score_mechanism_p(W,o)
    assert win(obs[a]-obs[b])==expected
    sym=score_sym_diff(W,o)
    u,v=np.nonzero(np.triu(W,1))
    weights=W[u,v]
    sims=np.array([draw(u,v,weights,o,a,b,10 if w==10 else 8,seed+i) for i in range(96)])
    assert np.allclose(sims[:,a]-sims[:,b],expected_gaps[seed],rtol=0,atol=1e-11)
    sd=sims[:,e].std(1)
    d=(sims[:,a]-sims[:,b])/np.where(sd>1e-12,sd,1)
    agg=m._zscore_on_elig(sims.mean(0),mask)
    ans={}
    for name,X in [('tfidf',M),('minilm',N)]:
        sem=m._zscore_on_elig(m._score_sem_centroid(X,nodes,o),mask)
        gap=sem[a]-sem[b]
        ans[name]=[float(win(gap/2)),win((gap+d)/2).tolist(),float(win((gap+agg[a]-agg[b])/2))]
    return ans

import ivrc_r9.exp3_g38_audit as m
base=Path(sys.argv[1])
emb,_=m.load_cached_embeddings(base/'minilm_vocab_cache_g38.npz')
texts,_=load_extended_gutenberg_tokens(base)
ctx=m._precompute_book_contexts(texts,ctx_win=10,max_scan=15000)
convs,_=load_locomo_conversations(base/'locomo10.json')
expected_gaps={}
old=json.loads((HERE/'prefix_draws.json').read_text())
result={}
with ThreadPoolExecutor(6) as pool:
    for r,(key,rows) in enumerate(old.items()):
        docdata={}
        for doc in sorted(set(q['doc'] for q in rows)):
            if key=='locomo10':
                c=next(x for x in convs if x['sample_id']==doc)
                items,vocab,*_=_extract_locomo_prefix_stream(c['tokens'],c['session_ids'],vocab_size=260,min_count=2,skip_top=5)
                M=m._build_locomo_ooc_tfidf(convs,doc,vocab,dim=32)
            else:
                a,b,d=(12000,3000,400) if key.endswith('_c') else (5000,1800,220)
                items,vocab,*_=_extract_prefix_vocab_stream(texts[doc],vocab_prefix_len=a,max_stream_len=b,vocab_size=d)
                M=m._build_out_of_book_embeddings_fast(ctx,doc,vocab,dim=32)
            docdata[doc]=items,M,m._embed_matrix_for_vocab(vocab,emb)
        jobs=[]
        for j,q in enumerate(rows):
            seed=23000000+100000*r+j*100
            expected_gaps[seed]=q['gaps']
            items,M,N=docdata[q['doc']]
            h,w=(50,10) if key in ('gutenberg_a','gutenberg_b') else (15,4)
            jobs.append((items,q['t'],h,w,q['g'],seed,M,N))
        print('start',key,len(jobs),flush=True)
        result[key]=list(pool.map(probe,jobs))
        Path('r2/out/hybrid.json').write_text(json.dumps(result))
        print('done',key,flush=True)
