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
def draw(u0,v0,w,o,a,b,factor,seed,left,right):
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
        j=np.random.randint(left[i],right[i])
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
    # Same-weight edge switches preserve the incident weight multiset.
    weights=w.copy()
    assert (weights==w).all()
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
    assert np.max(np.abs(old-deg)) < 1e-9
    score=0.
    for hop in range(3):
        out=np.zeros(n)
        for i in range(m):
            out[u[i]]+=weights[i]*vec[v[i]]/deg[v[i]]
            out[v[i]]+=weights[i]*vec[u[i]]/deg[u[i]]
        vec=.85*out
        score+=vec[a]-vec[b]
    return score,acc/(m*factor),ret/m,np.abs(old-deg).sum()/old.sum()

def win(d):
    return np.where(d>1e-12,1.,np.where(d< -1e-12,0.,.5))

def probe(job):
    items,t,h,w,expected,seed=job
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
    ix=np.argsort(weights)
    u,v,weights=u[ix],v[ix],weights[ix]
    lo=np.searchsorted(weights,weights)
    hi=np.searchsorted(weights,weights,side="right")
    def run(i,scale):
        return draw(u,v,weights,o,a,b,scale*(10 if w==10 else 8),seed+i,lo,hi)
    sims=np.array([run(i,1) for i in range(96)])
    longer=np.array([run(i,2) for i in range(12)])
    return dict(g=float(expected),one=float(win(.85*(wp[a,0]-wp[b,0]))),sym=float(win(sym[a]-sym[b])),
                longer=longer.tolist(),singleton=float((hi-lo==1).mean()),gaps=sims[:,0].tolist(),accept=sims[:,1].mean(),retention=sims[:,2].mean(),drift=sims[:,3].mean())

def summarize(out):
    for key,data in out.items():
        vals=np.array([d['gaps'] for d in data])
        s={k:np.mean([d[k] for d in data]) for k in ['g','one','sym','accept','retention','drift']}
        s.update(n=len(data),mean_win=win(vals).mean(),score_then_win=win(vals.mean(1)).mean(),
                 MCSE=np.std(win(vals).mean(0),ddof=1)/np.sqrt(vals.shape[1]))
        print(key,s,flush=True)
if __name__=='__main__':
    if '--summary' in sys.argv:
        summarize(json.loads(Path("r2/out/weighted.json").read_text()))
        sys.exit()
    texts,_=load_extended_gutenberg_tokens(Path(sys.argv[1]))
    convs,_=load_locomo_conversations(Path(sys.argv[1])/'locomo10.json')
    src=json.loads((HERE/'exp3_g38_probes.json').read_text())['probes_by_dataset']
    out={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r,(key,probes) in enumerate(src.items()):
            rows=[p for p in probes if p['wp_ok']]
            if key=='locomo10':
                bydoc={c['sample_id']:_extract_locomo_prefix_stream(c['tokens'],c['session_ids'],vocab_size=260,min_count=2,skip_top=5)[0] for c in convs}
            else:
                size=(12000,3000,400) if key.endswith('_c') else (5000,1800,220)
                bydoc={d:_extract_prefix_vocab_stream(texts[d],vocab_prefix_len=size[0],max_stream_len=size[1],vocab_size=size[2])[0] for d in set(p['doc'] for p in rows)}
            h,w=(50,10) if key in ('gutenberg_a','gutenberg_b') else (15,4)
            jobs=[(bydoc[p['doc']],p['t'],h,w,p['wins_wp']['graph_p'],43000000+r*100000+j*100) for j,p in enumerate(rows)]
            print('Running',key,len(jobs),flush=True)
            out[key]=[dict(doc=p['doc'],t=p['t'],**v) for p,v in zip(rows,pool.map(probe,jobs))]
            summarize({key:out[key]})
            Path("r2/out/weighted.json").write_text(json.dumps(out,separators=(',',':')))


