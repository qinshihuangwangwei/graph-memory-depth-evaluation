"""Score-aware sensitivity with two additional group constraints. Exploratory."""
import json
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from replay import HERE,credit

def solve(rows,mode="both"):
    n=len(rows)
    i=np.repeat(np.arange(n),[len(r['js']) for r in rows])
    j=np.concatenate([r['js'] for r in rows])
    ref=j==np.array([r['ref'] for r in rows])[i]
    z=np.concatenate([r['dz'] for r in rows]).mean(axis=1)
    cost=np.concatenate([r['cost'] for r in rows])
    cap=abs(z[ref].sum())+1e-6*n
    budget=cost[ref].sum()+1e-6*n
    if mode=="distance": cap=n
    if mode=="mean": budget=100*n
    A=np.vstack([i==np.arange(n)[:,None],j==np.unique(j)[:,None],z*100,cost*100])
    lb=np.r_[np.ones(n),np.zeros(len(np.unique(j))),-100*cap,-np.inf]
    ub=np.r_[np.ones(n+len(np.unique(j))),100*cap,100*budget]
    wins={k:credit(np.concatenate([r['gap'][k] for r in rows])) for k in rows[0]['gap']}
    goals={'G':wins['G'],**{k+'-G':v-wins['G'] for k,v in wins.items() if k!='G'},
           'Hybrid-Dense':wins['Hybrid']-wins['Dense']}
    if mode!='both': goals={k:goals[k] for k in ('G','One-G','Dense-G')}
    ans={}
    for name,v in goals.items():
        ans[name]=[]
        for sign in (1,-1):
            opt=milp(2*sign*v,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),
                     options={'mip_rel_gap':0.,'time_limit':30})
            assert opt.success, opt.message
            sel=opt.x>.5
            assert np.array_equal(i[sel],np.arange(n)) and len(np.unique(j[sel]))==n
            assert abs(z[sel].sum())<=cap+1e-8 and cost[sel].sum()<=budget+1e-8
            assert abs(opt.fun-2*sign*v[sel].sum())<1e-6
            ans[name].append(dict(total=float(v[sel].sum()),witness=j[sel].tolist()))
    return ans

if __name__=='__main__':
    groups=json.loads((HERE/'edges.json').read_text())['groups']
    out={}
    for mode in ('distance','mean','both'):
      out={}
      for s in groups[0]['suites']:
        data={}
        n=0
        for g in groups:
            print(s,g['id'],flush=True)
            rows=g['suites'][s]['MB']['selected']
            n+=len(rows)
            data[g['id']]=solve(rows,mode)
        pooled={k:[sum(d[k][ix]['total'] for d in data.values())/n for ix in (0,1)] for k in next(iter(data.values()))}
        out[s]=dict(pooled=pooled,groups=data)
        print(pooled,flush=True)
        (HERE/('balanced.json' if mode=='both' else mode+'.json')).write_text(json.dumps(out))

