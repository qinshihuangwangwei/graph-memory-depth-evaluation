"""Finite assignment sweep over a shared third-hop coefficient, with exact threshold events."""
from fractions import Fraction
from collections import defaultdict
from pathlib import Path
import numpy as np
import json
from replay import bounds,credit,HERE

def sweep(eps):
    groups=json.loads((HERE/'edges.json').read_text())['groups']
    events=defaultdict(list)
    state=[]
    current=np.zeros((len(groups),3))
    def refresh(k):
        i,j,ref,y,n=state[k]
        lo,hi=bounds(i,j,y,n)
        current[k]=[lo,y[ref].sum(),hi]
    for k,g in enumerate(groups):
        rows=g['suites']['heterogeneous_operational']['MB']['selected']
        i=np.repeat(np.arange(len(rows)),[len(r['js']) for r in rows])
        j=np.concatenate([r['js'] for r in rows])
        ref=j==np.array([r['ref'] for r in rows])[i]
        a,b=[np.concatenate([r['gap'][m] for r in rows]) for m in ('One','G')]
        y=np.zeros(len(a))
        for ix,(x,z) in enumerate(zip(a,b)):
            if z==x: continue
            start=Fraction(float(x))
            slope=Fraction(float(z))-start
            for threshold,lower in [(-eps,True),(eps,False)]:
                t=(Fraction(threshold)-start)/slope
                if 0<=t<=1:
                    # signed jump of 1/2. At the breakpoint the tie is included.
                    step=.5 if slope>0 else -.5
                    on_event=lower==(slope>0)
                    if (t==0 and on_event) or (t==1 and not on_event): continue
                    events[t].append((k,ix,step,on_event))
        state.append((i,j,ref,y,len(rows)))
        refresh(k)
    path=[]
    def record(t,side):
        path.append(dict(t=str(t),side=side,contrast=(current.sum(axis=0)/757).tolist()))
    record(Fraction(0),'at')
    for t in sorted(events):
        for phase in (True,False):
            touched=set()
            for k,ix,delta,at in events[t]:
                if phase==at:
                    state[k][3][ix]+=delta
                    touched.add(k)
            for k in touched: refresh(k)
            if touched: record(t,'at' if phase else 'right')
    record(Fraction(1),'at')
    d=np.array([v['contrast'] for v in path])
    expected=json.loads((HERE/'results.json').read_text())['heterogeneous_operational']['MB']['pooled']['One-G']
    if eps==1e-12: np.testing.assert_allclose(d[-1],-np.array(expected)[[4,2,0]])
    assert (d[0]==0.).all()
    for k,g in enumerate(groups):
        rows=g['suites']['heterogeneous_operational']['MB']['selected']
        a,b=[np.concatenate([r['gap'][m] for r in rows]) for m in ('One','G')]
        def point(x): return (x>eps).astype(float)+.5*(abs(x)<=eps)
        assert np.array_equal(state[k][3],point(b)-point(a))
    lo=np.argmin(d,axis=0)
    hi=np.argmax(d,axis=0)
    summary=dict(crossings=sum(map(len,events.values())),breakpoints=len(events),minimum=d.min(0).tolist(),
                 maximum=d.max(0).tolist(),min_at=[float(Fraction(path[j]['t'])) for j in lo],
                 max_at=[float(Fraction(path[j]['t'])) for j in hi],endpoint=d[-1].tolist())
    print(summary)
    (HERE/('path.json' if eps else 'path_exact.json')).write_text(json.dumps(dict(summary=summary,path=path)))
if __name__=='__main__':
    sweep(1e-12)
    sweep(0.)

