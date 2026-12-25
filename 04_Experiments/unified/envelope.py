"""Exact lower-envelope sweep on integer cost and imbalance. Lines sorted by document ID."""
import itertools,math
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
SCALE=10**6
def pick(r,t):
    num,den=t.numerator,t.denominator
    return min(range(len(r['b'])),key=lambda j:(int(r['c'][j])*den+int(r['h'][j])*num,int(r['b'][j])))
def hull(r):
    # A line supported only at one tie must survive. Use strict popping.
    order=sorted(range(len(r['b'])),key=lambda j:(-int(r['h'][j]),int(r['c'][j]),int(r['b'][j])))
    out=[];seen=set()
    for j in order:
        h=int(r['h'][j])
        if h in seen:continue
        seen.add(h)
        t=None
        while out:
            e,i=out[-1]
            t=F(int(r['c'][j])-int(r['c'][i]),int(r['h'][i])-h)
            if e is None or t>=e:break
            out.pop()
        out.append((t,j))
    return out
def sweep(rows):
    """Return representatives and totals (h, distance, arbitrary additive statistics)."""
    events=defaultdict(list)
    init=[]
    for i,r in enumerate(rows):
        chain=hull(r)
        k=chain[0][1]
        init.append(k)
        for z,g in itertools.groupby(chain[1:],key=lambda e:e[0]):
            # Chronological tie rule. Preserve singleton-touch lines.
            ids=[k]+[b for _,b in g]
            events[z].append((i,k,min(ids,key=lambda j:r['b'][j]),ids[-1]))
            k=ids[-1]
    points=sorted(events)
    def interior(a,b):
        if (a is None or a<0) and (b is None or b>0):return F(0)
        if a is None:return b-1
        if b is None:return a+1
        return (a+b)/2
    vals=[np.column_stack((r['h'],r['c'],r['v'])) for r in rows]
    curr=sum(v[j] for v,j in zip(vals,init))
    stats=[curr.copy()]
    rep=[interior(None,points[0] if points else None)]
    for k,t in enumerate(points):
        for i,b,j,a in events[t]:curr+=vals[i][j]-vals[i][b]
        stats.append(curr.copy());rep.append(t)
        for i,b,j,a in events[t]:curr+=vals[i][a]-vals[i][j]
        stats.append(curr.copy());rep.append(interior(t,points[k+1] if k+1<len(points) else None))
    m=np.stack(stats)
    assert np.all(np.diff(m[:,0])<=0) and len(rep)<=2*sum(len(r['b'])-1 for r in rows)+1
    base=rep.index(F(0))
    best=min(range(len(rep)),key=lambda j:(abs(m[j,0]),m[j,1],abs(rep[j]),rep[j]))
    for j in {base,best}:
        assert np.array_equal(sum(v[pick(r,rep[j])] for v,r in zip(vals,rows)),m[j])
    return rep,m,base,best
def check():
    rng=np.random.default_rng(20261221)
    for _ in range(160):
        rows=[];breaks={F(0)}
        for i in range(4):
            n=6
            h=rng.integers(-3,4,n)
            c=rng.integers(0,8,n)
            rows.append(dict(h=h,c=c,b=np.arange(n),v=rng.integers(-2,3,(n,2))))
            for a,b in itertools.combinations(range(n),2):
                if h[a]!=h[b]:breaks.add(F(int(c[b]-c[a]),int(h[a]-h[b])))
        rep,y,k,j=sweep(rows)
        assert y[k,1]==min(y[:,1])
        xs=sorted(breaks)
        xs=xs+[xs[0]-1,xs[-1]+1]+[(a+b)/2 for a,b in zip(xs,xs[1:])]
        brute={tuple(sum(np.r_[r['h'][a],r['c'][a],r['v'][a]] for r in rows for a in [pick(r,t)])) for t in xs}
        assert brute==set(map(tuple,y))
    print('PASS 160 exhaustive line arrangements including repeated slopes and coincident breakpoints')
if __name__=='__main__':check()
