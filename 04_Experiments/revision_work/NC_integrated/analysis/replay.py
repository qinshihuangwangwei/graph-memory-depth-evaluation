"""Compute assignment bounds and diagnostics from anonymized numeric inputs."""
import itertools, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance
HERE=Path(__file__).resolve().parent
TOL=1e-12

def credit(g):
    return (g>TOL).astype(float)+0.5*(abs(g)<=TOL)

def bounds(i,j,x,n):
    """Sums over full row assignments. Every row has its own reference witness."""
    C=np.full((n,max(j)+1),np.inf)
    ans=[]
    for sign in (1,-1):
        C[i,j]=sign*x
        r,c=linear_sum_assignment(C)
        assert len(c)==n and np.isfinite(C[r,c]).all()
        ans.append(float(sign*C[r,c].sum()))
    return ans

def group(rows):
    n=len(rows)
    assert n>0 and len({r['ref'] for r in rows})==n
    i=np.repeat(np.arange(n),[len(r['js']) for r in rows])
    j=np.concatenate([r['js'] for r in rows])
    ref=j==np.array([r['ref'] for r in rows])[i]
    assert ref.sum()==n
    cost=np.concatenate([r['cost'] for r in rows])
    near=cost<=cost[ref][i]
    gap={k:np.concatenate([r['gap'][k] for r in rows]) for k in rows[0]['gap']}
    vals={k:credit(g) for k,g in gap.items()}
    vals.update({k+'-G':v-vals['G'] for k,v in list(vals.items()) if k!='G'})
    vals['Hybrid-Dense']=vals['Hybrid']-vals['Dense']
    results={}
    for k,v in vals.items():
        lo,hi=bounds(i,j,v,n)
        a,b=bounds(i[near],j[near],v[near],n)
        y=v[ref].sum()
        assert lo<=a<=y<=b<=hi
        results[k]=[lo,a,float(y),b,hi]
    dz=np.concatenate([r['dz'] for r in rows])[ref]
    return dict(n=n,edges=len(j),single=sum(len(r['js'])==1 for r in rows),
                totals=results),np.column_stack(([r['z'] for r in rows],dz,gap['G'][ref],vals['G'][ref]))

def summarize(groups,s,setting):
    data={}
    pairs=[]
    for g in groups:
        case=g['suites'][s][setting]
        data[g['id']],p=group(case['selected'])
        data[g['id']]['feasible']=case['feasible']
        pairs.append(p)
    p=np.vstack(pairs)
    z,dz,gap,win=p[:,:2],p[:,2:4],p[:,4],p[:,5]
    delta=dz.mean(axis=1)
    n=len(p)
    sizes=np.array([x['n'] for x in data.values()])
    out=dict(n=n,retention=n/1536,min_n=int(sizes.min()),limited=bool(n/1536<.3 or sizes.min()<15),
             single=sum(x['single'] for x in data.values()),edges=sum(x['edges'] for x in data.values()),
             feasible=sum(x['feasible'] for x in data.values()),mean=float(delta.mean()),sd=float(delta.std(ddof=1)),
             max_abs=float(abs(dz).max()),iqr=np.quantile(delta,[.25,.75]).tolist(),
             mean_abs_gap=float(abs(gap).mean()),p90_abs_gap=float(np.quantile(abs(gap),.9)),
             marginal_W1=[wasserstein_distance(z[:,k],z[:,k]-dz[:,k]) for k in (0,1)],
             strata=[[int(mask.sum()),float(win[mask].sum())] for mask in (delta>TOL,delta<-TOL,abs(delta)<=TOL)],
             dialogue=data,pooled={},equal_weight={},loco_min={},loco_max={})
    for k in data[groups[0]['id']]['totals']:
        v=np.array([d['totals'][k] for d in data.values()])
        out['pooled'][k]=(v.sum(axis=0)/n).tolist()
        out['equal_weight'][k]=(v/sizes[:,None]).mean(axis=0).tolist()
        loco=(v.sum(axis=0)-v)/(n-sizes[:,None])
        out['loco_min'][k]=loco.min(axis=0).tolist()
        out['loco_max'][k]=loco.max(axis=0).tolist()
    return out

def main():
    groups=json.loads((HERE/'edges.json').read_text())['groups']
    assert len(groups)==10 and sum(len(g['rr']) for g in groups)==1536
    out={s:{t:summarize(groups,s,t) for t in cases} for s,cases in groups[0]['suites'].items()}
    m=out['heterogeneous_operational']['MB']
    assert m['n']==757 and round(m['pooled']['G'][2],4)==.5238
    out['retrieval']={}
    for k in groups[0]['rr'][0]:
        v=np.array([[sum(r[k] for r in g['rr']),len(g['rr']),sum(r[k]-r['G'] for r in g['rr'])] for g in groups])
        diff=v[:,2]
        flips=np.array(list(itertools.product([-1,1],repeat=len(v))))
        out['retrieval'][k]=dict(pooled=v[:,0].sum()/1536,vs_G=diff.sum()/1536,
            dialogue=(v[:,0]/v[:,1]).tolist(),delta=(diff/v[:,1]).tolist(),
            p_flip_vs_G=float(np.mean(abs(flips@diff)>=abs(diff.sum())-1e-12)))
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for s in list(out)[:2]:
        print(s)
        for t,a in out[s].items():
            print(t,a['n'],a['min_n'],a['single'],*[round(a[k],6) for k in ('mean','sd','mean_abs_gap')],np.round(a['pooled']['G'],4))
        for k,v in out[s]['MB']['pooled'].items(): print(k,np.round(v,4))
    for k,v in out['retrieval'].items(): print(k,round(v['pooled'],5),sum(d>0 for d in v['delta']),v['p_flip_vs_G'])
if __name__=='__main__':
    main()
