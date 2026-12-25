"""Independent small-instance enumeration, witness validation and manuscript checks."""
import itertools,json,math
from pathlib import Path
import numpy as np
from replay import HERE,bounds,group
from balanced import solve

def load(name):
    return json.loads((HERE/(name+'.json')).read_text())

def objective(r,j,k):
    def win(m):
        d=r['gap'][m][j]
        return 1. if d>1e-12 else 0. if d< -1e-12 else .5
    return win(k) if '-' not in k else win(k.split('-')[0])-win(k.split('-')[1])

def quality(rows,ix):
    return sum(r['cost'][j] for r,j in zip(rows,ix)),abs(sum(sum(r['dz'][j])/2 for r,j in zip(rows,ix)))

def allowed(rows,ix,mode):
    if len({r['js'][j] for r,j in zip(rows,ix)})!=len(rows): return False
    c,h=quality(rows,ix)
    c0,h0=quality(rows,[r['js'].index(r['ref']) for r in rows])
    slack=1e-6*len(rows)+1e-8
    return (mode=='mean' or c<=c0+slack) and (mode=='distance' or h<=h0+slack)

def verify_toys():
    rng=np.random.default_rng(809)
    for k in range(100):
        n=k%5+1
        a=rng.integers(-2,3,size=(n,n+1))*.5
        mask=rng.random(a.shape)>.4
        np.fill_diagonal(mask,True)
        i,j=np.nonzero(mask)
        vals=[sum(a[r,c] for r,c in enumerate(p)) for p in itertools.permutations(range(n+1),n)
              if all(mask[r,c] for r,c in enumerate(p))]
        assert bounds(i,j,a[i,j],n)==[min(vals),max(vals)]
    for _ in range(8):
        rows=[dict(js=list(range(4)),ref=i,cost=rng.random(4),dz=rng.uniform(-.5,.5,(4,2)),
                   gap={k:rng.integers(-1,2,4) for k in ('G','One','Hybrid','Dense')}) for i in range(3)]
        for mode in ('mean','distance','both'):
            opt=solve(rows,mode)
            for k,solutions in opt.items():
                vals=[sum(objective(r,j,k) for r,j in zip(rows,p)) for p in itertools.permutations(range(4),3)
                      if allowed(rows,p,mode)]
                assert [x['total'] for x in solutions]==[min(vals),max(vals)]

def verify_witnesses(groups,res):
    cnt=0
    for name in ('mean','distance','balanced'):
        obj=load(name)
        for s,data in obj.items():
            totals={k:np.zeros(2) for k in data['pooled']}
            for g in groups:
                rows=g['suites'][s]['MB']['selected']
                for k,pair in data['groups'][g['id']].items():
                    for h,x in enumerate(pair):
                        assert len(rows)==len(x['witness'])
                        ix=[r['js'].index(b) for r,b in zip(rows,x['witness'])]
                        assert allowed(rows,ix,name)
                        v=sum(objective(r,j,k) for r,j in zip(rows,ix))
                        assert v==x['total']
                        totals[k][h]+=v
                        cnt+=1
            for k,v in totals.items():
                a=res[s]['MB']
                np.testing.assert_allclose(v/a['n'],data['pooled'][k],atol=1e-14,rtol=0)
                l,_,y,_,h=a['pooled'][k]
                x,z=data['pooled'][k]
                assert l<=x<=y<=z<=h
    return cnt

def audit():
    verify_toys()
    res=load('results')
    groups=load('edges')['groups']
    n=verify_witnesses(groups,res)
    s='heterogeneous_operational'
    a=res[s]['MB']
    assert [a[k] for k in ('n','edges','feasible','single')]==[757,2008,843,273]
    assert a['strata']==[[385,383],[353,4],[19,9.5]]
    np.testing.assert_equal(np.round(a['pooled']['G'],4),[.5066,.5238,.5238,.6321,.7517])
    np.testing.assert_equal(np.round(load('balanced')[s]['pooled']['G'],4),[.5185,.5284])
    relaxed=[]
    for g in groups:
        rows=g['relaxed']
        for r,p in zip(rows,g['suites'][s]['MB']['selected'],strict=True):
            assert (r['q'],r['ref'])==(p['q'],p['ref']) and set(p['js'])<=set(r['js'])
        relaxed.append(group(rows)[0])
    fixed={k:(np.sum([g['totals'][k] for g in relaxed],axis=0)/757).tolist() for k in relaxed[0]['totals']}
    for k,v in fixed.items():
        l,_,y,_,h=a['pooled'][k]
        assert v[0]<=l<=y<=h<=v[4] and v[2]==y
    for k,data in load('books').items():
        rows=[p for book in data['data'].values() for p in book['retained']]
        assert len(rows)==data['summary']['n']
        for m,v in data['summary']['pooled'].items():
            assert all(x['win'][m][0]<=x['win'][m][1]<=x['win'][m][2] for x in rows)
            np.testing.assert_allclose(v,np.mean([x['win'][m] for x in rows],axis=0))
    output=dict(exhaustive_assignments=100,exhaustive_budget_instances=24,validated_witnesses=n,
                fixed_query_relaxed_edges=sum(r['edges'] for r in relaxed),fixed_query_relaxed=fixed)
    (HERE/'verification.json').write_text(json.dumps(output,indent=2))
    print('PASS',n,output['fixed_query_relaxed_edges'],fixed['Dense-G'],fixed['G'])
if __name__=='__main__':
    audit()
