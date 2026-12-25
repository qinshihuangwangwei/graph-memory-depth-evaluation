from shared import *
import itertools
rng=np.random.default_rng(SEED)
out=[];vec=[];h5=[];summary=[]
for sig,lbl,g,scores,group in cases(True):
 sid=sig.sample_id
 n=g.n_utt
 rows=[r for r in csv.DictReader(open('pairs.csv')) if r['sid']==sid and r['scope']=='native' and r['design']=='H5']
 M=np.full((len(rows),n),np.inf)
 O=M.copy()
 for j,row in enumerate(rows):
    q=lbl.qa_answerable[int(row['i'])]
    o=scores[q.qa_uid]['o_q']
    t=int(row['t'])
    bfs=bfs_distances_from_seed(g,o)
    wp=walk_profile(g,o,L=3)[:n]
    z,hops=compute_bipartite_wp_rank_z(wp)
    f=standardize_features_over_pool(build_utterance_feature_matrix(sig,g,bfs,suite='heterogeneous_operational'))
    neg=np.setdiff1d(np.arange(n),q.evidence_turn_indices)
    js=match_single_probe_greedy(t,neg,f,bfs,z)['wp_feasible_negs']
    y=scores[q.qa_uid]['scores_utt']['graph_p']
    one=.85*wp[:,0]
    M[j,js]=credit(y[t]-y[js])
    O[j,js]=credit(one[t]-one[js])-M[j,js]
    assert M[j,int(row['b'])]==float(row['G5'])
 for name,Z in [('G5',M),('OG5',O)]:
    for sign in (1,-1):
        r,c=linear_sum_assignment(np.where(np.isfinite(Z),sign*Z,np.inf))
        h5.append(dict(sid=sid,name=name,sign=sign,n=len(rows),edges=np.isfinite(Z).sum(),total=Z[r,c].sum(),idx=' '.join(map(str,c))))
b=load_locomo10_verified()
for sig,lbl,g,scores,group in cases():
 sid=sig.sample_id
 n=g.n_utt
 s=ref(group)
 for scope in ['native','fixed','refit']:
    ids=sorted(int(r['i']) for r in csv.DictReader(open('pairs.csv')) if r['sid']==sid and r['scope']==scope and r['design']=='A')
    mat=np.zeros((len(ids),n,2))
    allowed=np.ones((len(ids),n),bool)
    for j,i in enumerate(ids):
        q=lbl.qa_answerable[i]
        x=scores[q.qa_uid]
        allowed[j,list(q.evidence_turn_indices)]=False
        t=q.evidence_turn_indices[0]
        for k,y in enumerate([x['scores_utt']['graph_p'],.85*(g.P_T@x['o_q'])[:n]]):
            mat[j,:,k]=credit(y[t]-y)
            assert abs(mat[j,allowed[j],k].mean()-group['uniform'][i][['G','One'][k]])<1e-12
    draws=0
    r=np.arange(len(ids))
    while draws<2000:
        c=rng.permutation(n)[:len(ids)]
        if allowed[r,c].all():
            val=mat[r,c].sum(0)
            out.append(dict(scope=scope,sid=sid,draw=draws,n=len(ids),G=val[0],OG=val[1]-val[0]))
            draws+=1
    for j,i in enumerate(ids):
        v=mat[j,allowed[j]].mean(0)
        vec.append(dict(scope=scope,sid=sid,i=i,G=v[0],OG=v[1]-v[0]))
dump('uniform_draws',out)
dump('expected',vec)
dump('E5_bounds',h5)
for d in [b.evidence_cleaning_audit,b.blip_provenance_audit,b.temporal_leakage_summary]:
 print({k:v for k,v in d.items() if isinstance(v,(int,float,bool))})
print('nonascii',sum(any(ord(c)>127 for c in u.raw_text) for s in b.signals for u in s.utterances))
