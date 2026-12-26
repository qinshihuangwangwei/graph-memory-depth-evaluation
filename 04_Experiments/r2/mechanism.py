"""Expose hop-wise gaps and cutoff effects of Exp 1D, including ties."""
from audit import *
import sys
sys.path.insert(0,'code')
import ivrc_r9.exp1_dense_bound as m
from scipy.stats import ttest_1samp
old=json.load(open('results/synthetic/exp1_dense_bound.json'))
groups=old['exp1d_single_confound_matrix']
rows=[]
for seed in range(old['exp1a_exact_auto']['seed_range'][0],old['exp1a_exact_auto']['seed_range'][1]+1):
    for cf in ['base',*groups]:
        s=m._build_exact_auto_stream(seed) if cf=='base' else m._build_single_confound_stream(seed,cf)
        T=s['probe_t'];nodes,idx,W=m.build_cooccurrence_matrix(s['items'],T,m.WINDOW,m.GAMMA)
        o,last=m.build_trace_vector(s['items'],T,nodes,idx,m.H_TRACE,m.BETA)
        elig=m.eligible_mask(nodes,last,T,m.H_TRACE,m.H_REF)
        a,b=idx[s['target']],idx[s['decoy']]
        if cf=='base':
            K={}
            for op in m.ALL_GRAPH_OPERATORS:
                x=m.compute_operator(op,W,o,L=m.L_DEPTH,lam=m.LAM,alpha=m.PPR_ALPHA)
                K[op]=1+int(sum(elig&(x>x[a]+1e-12)))
            continue
        result=m._eval_pair(W,o,nodes,idx,elig,s['target'],s['decoy'],seed,k_eval_map=K)
        v=o.copy();gap=[]
        for j in range(3):
            v=.85*(W.T@(v/np.maximum(1e-15,W.sum(1))))
            gap.append(v[a]-v[b])
        assert abs(sum(gap)-result['mechanism_p']['score_diff'])<1e-10
        for op,r in result.items():
            rows.append(dict(seed=seed,arm=cf,op=op,win=r['win'],cut=r['delta_rand'],graph1=gap[0],graph2=gap[1],graph3=gap[2],strengthGap=W[a].sum()-W[b].sum()))
z=save(rows,'arm1')
result=[]
for (cf,op),q in z.groupby(['arm','op']):
    for y,ref,field in [('win',.5,'win_rate'),('cut',0,'mean_delta_at_cutoff')]:
        x=q[y].to_numpy()
        assert np.isclose(x.mean(),groups[cf][op][field])
        d=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        result.append(dict(arm=cf,op=op,stat=y,mean=x.mean(),lo=x.mean()-d,hi=x.mean()+d,p=ttest_1samp(x,ref).pvalue if d>0 else None,nonzero=sum(x!=ref)))
f=save(result,'confounds')
print(f[f.arm=='degree_hub'])
print(z.query("arm=='degree_hub' and op=='mechanism_p'").describe().to_string())
