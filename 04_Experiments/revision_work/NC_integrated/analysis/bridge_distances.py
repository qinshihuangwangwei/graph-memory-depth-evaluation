"""Separate nominal bridge length from actual shortest-path distance at full coupling."""
from synthetic import base
import numpy as np
import json
from ivrc_r9.exp2_coupling_mechanisms import (
    make_freq_invariant_stream,build_cooccurrence_matrix,build_trace_vector,eligible_mask,
    bfs_distances_from_trace,compute_operator,select_topk,WINDOW,GAMMA,H_TRACE,H_REF,BETA,
    FAR_FRAC,K_BUDGET,L_DEPTH,LAM,PPR_ALPHA)
def audit(length):
    streams=[]
    distances=[]
    ranks=[]
    tops=[]
    for seed in range(20000,20100):
        stream=make_freq_invariant_stream(seed,1.,bridge_hops=length,m_paths=1)
        rng=np.random.default_rng(seed*97+13)
        rr=[]
        for pr in stream.probes:
            far=[a for a,d in pr.distances.items() if d>FAR_FRAC*stream.T]
            if not far: continue
            t=pr.t
            nodes,idx,W=build_cooccurrence_matrix(stream.items,t,WINDOW,GAMMA)
            o,last=build_trace_vector(stream.items,t,nodes,idx,H_TRACE,BETA)
            el=eligible_mask(nodes,last,t,H_TRACE,H_REF)
            bfs=bfs_distances_from_trace(W,o)
            s=compute_operator("mechanism_p",W,o,L=L_DEPTH,lam=LAM,alpha=PPR_ALPHA)
            top=select_topk(s,nodes,el,K_BUDGET,tie_mode="randomized",rng=rng)
            assert not set(top).intersection(far)
            tops.extend((int(bfs[idx[a]]),int(t-last[a])) for a in top)
            ds=[int(bfs[idx[a]]) if a in idx and el[idx[a]] else -1 for a in far]
            for a,d in zip(far,ds):
                if 0<d<=3:
                    gap=s[el]-s[idx[a]]
                    ranks.append([d,1+int((gap>1e-12).sum())+.5*(int((abs(gap)<=1e-12).sum())-1)])
            distances.extend(ds)
            rr.append([np.mean([(0<d<=L) for d in ds]) for L in (1,2,3)])
        streams.append(np.mean(rr,axis=0))
    h,age=np.array(tops).T
    a=np.array(ranks)
    return dict(reach=np.mean(streams,axis=0).tolist(),total=len(distances),slots=len(h),
                top_onehop=float((h==1).mean()),top_recent=float((age<=200).mean()),
                top_middle=float(((age>200)&(age<=700)).mean()),
                med_rank_by_distance={str(d):float(np.median(a[a[:,0]==d,1])) for d in (1,2,3) if d in a[:,0]},
                all_reachable_median=float(np.median(a[:,1])))
if __name__=='__main__':
    d={L:audit(L) for L in (2,3)}
    assert np.allclose([d[2]['reach'][-1],d[3]['reach'][-1]],[.9736,.9133],atol=.00005)
    print(d)
    (base/'bridge_distances.json').write_text(json.dumps(d,indent=2))

