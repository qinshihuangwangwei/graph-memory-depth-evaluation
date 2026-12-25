"""Verify both coefficient sweeps directly on every cell, plus reported aggregates."""
from pathlib import Path
from fractions import Fraction as F
import json
import numpy as np
from scipy.stats import t
from replay import credit, bounds
here=Path(__file__).resolve().parent
def read(stem):
    return json.loads((here/(stem+'.json')).read_text())
groups=read("edges")["groups"]
data=[]
loco=[]
for g in groups:
    rows=g["suites"]["heterogeneous_operational"]["MB"]["selected"]
    n=len(rows)
    i=np.repeat(np.arange(n),[len(r['js']) for r in rows])
    j=np.concatenate([r['js'] for r in rows])
    keep=j==np.array([r['ref'] for r in rows])[i]
    a,b=[np.concatenate([r['gap'][m] for r in rows]) for m in ('One','G')]
    data.append((n,i,j,keep,a,b))
    loco.append([n,credit(b[keep]).sum()])
def check_path(eps,stem):
    # Express all binary floats in a single power-of-two unit. Recompute the
    # comparison with integer arithmetic at each boundary AND midpoint.
    archive=read(stem)
    values=[i for row in data for v in row[4:] for i in v]+[eps]
    den=max(float(x).as_integer_ratio()[1] for x in values)
    def scaled(a):return int(F(float(a))*den)
    h=scaled(eps)
    roots={F(0),F(1)}
    scores=[]
    for n,i,j,keep,a,b in data:
        pairs=[(scaled(x),scaled(z)) for x,z in zip(a,b)]
        for x,z in pairs:
            if x!=z:
                for y in {-h,h}:
                    v=F(y-x,z-x)
                    if 0<=v<=1:roots.add(v)
        scores.append((n,i,j,keep,pairs,np.array([int(x>h)+int(x>=-h) for x,z in pairs])))
    events=sorted(roots)
    # Each event may have only left or only right changes in the incremental archive.
    trace={(F(r['t']),r['side']):r['contrast'] for r in archive['path']}
    expected=None
    low=[]; high=[]; observed=[]; end_positive=F(0)
    for k,u in enumerate(events):
        samples=[('at',u)]
        if k+1<len(events):samples.append(('right',(u+events[k+1])/2))
        for side,v in samples:
            expected=trace.get((u,side),expected)
            p=v.numerator;q=v.denominator
            total=np.zeros(3)
            for n,i,j,keep,pairs,baseline in scores:
                raw=[(q-p)*x+p*z for x,z in pairs]
                tol=q*h
                y=(np.array([int(x>tol)+int(x>=-tol) for x in raw])-baseline)*.5
                l,r=bounds(i,j,y,n)
                total += np.array([l,y[keep].sum(),r])
            assert np.array_equal(total/757,expected)
            if total[0]>0:end_positive=events[k+1] if side=='right' else u
            observed.append(total/757)
    assert np.array_equal(np.min(observed,axis=0),archive['summary']['minimum'])
    assert np.array_equal(np.max(observed,axis=0),archive['summary']['maximum'])
    if eps: assert 4e-9<float(end_positive)<4.01e-9
    else: assert end_positive==0
    return dict(cells=len(observed),last_positive_limit=float(end_positive))
def check_loco():
    result={}
    for k in range(-1,10):
        n,w=np.array([r for i,r in enumerate(loco) if k!=i]).T
        p=w.sum()/n.sum()
        m=len(n)
        err=np.sqrt(m/(m-1)*((w-n*p)**2).sum())/n.sum()*t.ppf(.95,m-1)
        result[groups[k]['id'] if k>=0 else 'all']=[p,p-err,p+err]
    assert [i for i,v in result.items() if v[2]>=.55]==['conv-30','conv-48','conv-49','conv-50']
    return result
def check_prefix():
    p=read("prefix_draws")
    out={}
    for k,expected in zip(['gutenberg_a','gutenberg_b','gutenberg_c','locomo10'],
                          [[693,.5368,.5238,.5483,.4973,.4805,.0017,.2101],
                           [649,.5023,.5223,.4961,.5004,.5023,.0019,.2098],
                           [675,.5244,.5141,.5333,.5026,.5319,.0019,.1174],
                           [247,.6397,.5870,.6437,.4986,.5223,.0037,.1798]],strict=True):
        rows=p[k]
        x=np.array([r['gaps'] for r in rows])
        assert x.shape==(expected[0],96) and np.isfinite(x).all()
        vals=[len(rows),*[np.mean([r[u] for r in rows]) for u in ['g','one','sym']],
              credit(x).mean(),credit(x.mean(1)).mean(),credit(x).mean(0).std(ddof=1)/np.sqrt(96),
              np.mean([r['drift'] for r in rows])]
        np.testing.assert_array_equal(np.round(vals,4),expected)
        out[k]=vals
    return out
def check_seeds():
    data=read('linking')
    for key in ['S1','S2']:
        rows=[g[key] for g in data['groups']]
        assert sum(v['n'] for v in rows)==1536
        assert all(v['Rec']<v['G'] for v in rows)
        for name in ['Rec','G','PPR','One','Hybrid','Dense','empty']:
            np.testing.assert_allclose(sum(v[name] for v in rows)/1536,data['summary'][key][name])
        for name in ['One-G','Dense-G']:
            np.testing.assert_allclose(np.sum([r['contrast'][name] for r in rows],axis=0)/757,
                                       data['summary'][key]['contrast_margins'][name])
    return data['summary']
if __name__=='__main__':
    out=dict(deletions=check_loco(),prefix=check_prefix(),seeds=check_seeds(),
             sweep=check_path(1e-12,'path'),zero=check_path(0.,'path_exact'))
    (here/'extended_checks.json').write_text(json.dumps(out,indent=2))
    print('PASS',out['sweep'],out['zero'])

