"""Joint robustness to selector tilt and output drift. Also independently rebuild every support cell."""
from evaluate import O,R,credit,write,TOL
from envelope import F,pick,hull
import numpy as np,pandas as pd
from scipy.sparse import coo_matrix
def load(ds):
    f=pd.read_csv(R/f'edges_{ds}.csv',float_precision='round_trip')
    p=pd.read_csv(R/f'path_{ds}.csv',float_precision='round_trip')
    t=list(map(F,p.t));where={x:i for i,x in enumerate(t)}
    # Reconstruct all line supports directly by intersecting half-lines for each candidate.
    a=[];b=[];values=[]
    for _,g in f.groupby('uid',sort=False):
        hh=g.h.tolist();cc=g.c.tolist()
        for j,(h,c) in enumerate(zip(hh,cc)):
            lo=hi=None;ok=True;closed=[True,True]
            for k,(hk,ck) in enumerate(zip(hh,cc)):
                if k==j:continue
                if h==hk:
                    if (ck,k)<(c,j):ok=False;break
                    continue
                u=F(ck-c,h-hk)
                if h<hk:
                    if lo is None or lo<u:lo=u;closed[0]=j<k
                    elif lo==u:closed[0]&=j<k
                else:
                    if hi is None or hi>u:hi=u;closed[1]=j<k
                    elif hi==u:closed[1]&=j<k
            if not ok or (lo!=None and hi!=None and (lo>hi or (lo==hi and not all(closed)))):continue
            i=0 if lo==None else where[lo]+int(not closed[0])
            z=len(t) if hi==None else where[hi]+int(closed[1])
            assert i<z
            a.append(i);b.append(g.index[j]);values.append(1)
            if z<len(t):a.append(z);b.append(g.index[j]);values.append(-1)
    m=coo_matrix((values,(a,b)),shape=(len(t),len(f))).tocsr()
    n=f.uid.nunique()
    def score(v):return np.cumsum(m@v,axis=0)/n
    assert (score(np.ones(len(f)))==1).all()
    assert np.allclose(score(f.v.to_numpy()),p.neural)
    assert np.allclose(score(f.h.to_numpy())/1e6,p.h)
    assert np.allclose(score(f.c.to_numpy())/1e6,p.cost)
    assert np.all(abs(score(f.D.to_numpy())[where[F(0)]]-1)<1e-10)
    return f,p,score
def analysis(ds):
    f,p,score=load(ds)
    g=f.g1.to_numpy();h=f.g3.to_numpy()
    assert np.array_equal(credit(g)-credit(h),f.v)
    n=f.uid.nunique()
    def endpoints(r):
        return np.stack((credit(g-2*r)-credit(h+2*r),credit(g+2*r)-credit(h-2*r)),1)
    def extremes(r):
        v=endpoints(r)
        z=score(v)
        return {'path':np.array([z[:,0].min(),z[:,1].max()]),**{s:f[s].to_numpy()@v/n for s in ['D','H']}}
    budgets=[0,.001,.01,.05,.10]
    records=[]
    for e in budgets:
        for s,(a,b) in extremes(e).items():
            records.append(dict(ds=ds,budget=e,scope=s,lo=a,hi=b))
    for s in ['path','D','H']:
        for k in [0,1]:
            def reached(r):return (-1)**k*extremes(r)[s][k]<=0
            lo=hi=0.
            if not reached(0):
                hi=max(max(abs(g)),max(abs(h)))+1.
                for _ in range(45):
                    mid=(lo+hi)/2
                    if reached(mid):hi=mid
                    else:lo=mid
                assert reached(hi) and not reached(lo) and hi-lo<1e-9
            for x in records:
                if x['scope']==s:x[['radiusNonpositive','radiusNonnegative'][k]]=hi
    print(ds,n,len(f),len(p),'discordant rows',f[f.v!=0].uid.nunique(),'varying rows',sum(f.groupby('uid').v.nunique()>1))
    for x in records:
        if x['budget']==0 or (x['budget']==.01 and x['scope']=='path'):print(x)
    return records
if __name__=='__main__':
    rows=[]
    for ds in ['LC','LM','LT']:rows+=analysis(ds)
    write('robustness',rows)
