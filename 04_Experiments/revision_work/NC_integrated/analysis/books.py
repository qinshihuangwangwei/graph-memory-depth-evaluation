"""Transfer across dynamic prefixes. Preserve the original probe stream and vary only edge lags."""
import sys, json
import numpy as np
from scipy.stats import rankdata
from replay import HERE,credit
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'code'))
from ivrc_r9.gutenberg_extended_corpus import load_extended_gutenberg_tokens,EXTENDED_CORPUS_FILES
from ivrc_r9.exp3_realtext_audit import _extract_prefix_vocab_stream
from ivrc_r9.operators import (build_cooccurrence_matrix,build_trace_vector,eligible_mask,
    bfs_distances_from_trace,walk_profile,score_sym_diff,score_recv_norm_tau,score_mechanism_p)

def raw_window(pos,ids,n,w):
    W=np.zeros((n,n))
    for k in range(1,w+1):
        diff=pos[k:]-pos[:-k]
        mask=(diff<=w)&(ids[k:]!=ids[:-k])
        u,v=ids[k:][mask],ids[:-k][mask]
        weights=.9**(diff[mask]-1)
        np.add.at(W,(u,v),weights)
        np.add.at(W,(v,u),weights)
    return W

def probe(items,pos,t,window,h,raw):
    nodes,idx,W=build_cooccurrence_matrix(items,t,window,.9)
    o,last=build_trace_vector(items,t,nodes,idx,h,.8)
    elig=eligible_mask(nodes,last,t,h,h)
    a=idx[items[t]]
    if not elig[a] or elig.sum()<20: return None
    if raw: W=raw_window(pos[:t],np.searchsorted(nodes,items[:t]),len(nodes),window)
    bfs=bfs_distances_from_trace(W,o)
    wp=walk_profile(W,o,L=3)
    counts=np.bincount(items[:t])
    f=np.column_stack((np.log1p(counts[nodes]),np.log1p([t-last[x] for x in nodes]),
                       np.log1p((W>0).sum(1)),np.log1p(W.sum(1)),np.where(bfs>=0,bfs,10)))
    z=rankdata(wp[elig],axis=0)/(elig.sum()+1)
    x=np.column_stack((f[elig],z))
    sd=x.std(0)
    x=(x-x.mean(0))/np.where(sd>np.array([1e-9]*5+[1e-12]*3),sd,1.)
    e=np.flatnonzero(elig)
    diff=x-x[e==a]
    ok=np.all(abs(diff)<=np.array([.45,.35,.45,.25,.45,.5,.5,.5]),axis=1)&(e!=a)&(bfs[e]==bfs[a])
    j=e[ok]
    if not len(j): return {}
    ref=np.argmin(np.linalg.norm(diff[ok],axis=1))
    scores=dict(G=score_mechanism_p(W,o),One=.85*wp[:,0],Sym=score_sym_diff(W,o),Rec=score_recv_norm_tau(W,o))
    w={k:credit(v[a]-v[j]) for k,v in scores.items()}
    w.update({k+'-G':v-w['G'] for k,v in list(w.items()) if k!='G'})
    return dict(t=t,n=len(j),win={k:[float(v.min()),float(v[ref]),float(v.max())] for k,v in w.items()})

def main():
    texts,_=load_extended_gutenberg_tokens()
    out={}
    for name,limit,cap,vocab,w,h in [('A',5000,1800,220,10,50),('B',5000,1800,220,10,50),('C',12000,3000,400,4,15)]:
        for raw in (False,True):
            data={}
            for fid in EXTENDED_CORPUS_FILES:
                items,_,pos,cut=_extract_prefix_vocab_stream(texts[fid],vocab_prefix_len=limit,
                                                            max_stream_len=cap,vocab_size=vocab)
                T=len(items)
                if T<600: continue
                gap=int(.35*T) if name=='B' else h
                cand=[]
                seen={}
                for t,x in enumerate(items):
                    if t>=int(.7*T) and pos[t]>=cut and x in seen and t-seen[x]>=gap: cand.append(t)
                    seen[x]=t
                probes=[probe(items,pos,t,w,h,raw) for t in cand[::max(1,len(cand)//30)][:30]]
                data[fid]=dict(total=sum(p is not None for p in probes),retained=[p for p in probes if p])
            pairs=[p for d in data.values() for p in d['retained']]
            summary=dict(eligible=sum(d['total'] for d in data.values()),n=len(pairs),
                         books=sum(bool(d['retained']) for d in data.values()),
                         single=sum(p['n']==1 for p in pairs),
                         pooled={k:np.mean([p['win'][k] for p in pairs],axis=0).tolist() for k in pairs[0]['win']})
            key=name+('_spaced' if raw else '_compressed')
            print(key,summary,flush=True)
            out[key]=dict(summary=summary,data=data)
            (HERE/'books.json').write_text(json.dumps(out))
if __name__=='__main__':
    main()
