"""Maximum-cardinality matching. Each witness is a list of zero-based global edge IDs."""
import os,time,csv,sys,warnings
from concurrent.futures import ProcessPoolExecutor
import scipy as sp,numpy as np,pandas as pd,psutil
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.optimize._highspy import _core
from scipy.sparse import coo_matrix,vstack
from pathlib import Path
root=Path('r2/out')
metrics=['G','One','Dense','NoTime','E5']
def solver(i,j,K,c,h,C,B,obj,seconds=6):
    m=len(i)
    a=np.arange(m)
    R=np.r_[i,j+max(i)+1]
    A=coo_matrix((np.ones(2*m),(R,np.tile(a,2))),shape=(max(R)+1,m)).tocsc()
    lb=np.r_[np.zeros(A.shape[0]),K,-100*B,-np.inf]
    ub=np.r_[np.ones(A.shape[0]),K,100*B,100*C]
    A=vstack([A,np.ones(m),100*h,100*c],format='csc')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*')
        return milp(obj,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),
                    options=dict(time_limit=seconds,mip_rel_gap=0.,threads=1,mip_feasibility_tolerance=1e-8))
def grid():
    yield 'free','free'
    for mode in ('cost','mean','both'):
        for s in ('zero','epsilon','1','2','3','4','5'):yield mode,s
def task(data):
    sid,scope,f=data
    pos=f.index.to_numpy()
    i,j=f.i.values,f.b.values
    K=int(f.H.sum())
    ref=f.H.values==1
    h,c=f.h.values,f.c.values
    C0,B0,S=c[ref].sum(),abs(h[ref].sum()),abs(h[ref]).sum()
    raw=f[metrics].values
    y=(raw>1e-12).astype(int)*2+(abs(raw)<=1e-12)
    y[:,1:]-=y[:,[0]]
    hits=[]
    proc=psutil.Process()
    for mode,s in grid():
        eps=1e-6*K if s=='epsilon' else 0
        v=int(s)/100 if s.isnumeric() else 0
        C=C0*(1+v)+eps if mode in ('cost','both') else np.inf
        B=B0+S*v+eps if mode in ('mean','both') else np.inf
        for name,x in zip(metrics,y.T):
            for sign in (1,-1):
                start=time.perf_counter()
                opt=solver(i,j,K,c,h,C,B,sign*x)
                sec=time.perf_counter()-start
                assert opt.status in (0,1), (sid,scope,mode,s,name,opt.message)
                w=ref if opt.x is None else opt.x>.5
                assert sum(w)==K and len(set(i[w]))==len(set(j[w]))==K
                assert abs(sum(h[w]))<=B+1e-8 and sum(c[w])<=C+1e-8
                if opt.x is not None:assert abs(opt.fun-sign*sum(x[w]))<1e-6
                score=sum(x[w])/2
                bound=opt.mip_dual_bound*sign/2 if opt.mip_dual_bound is not None else -sign*K
                info=proc.memory_info()
                hits.append(dict(sid=sid,scope=scope,mode=mode,slack=s,goal=name,side='min' if sign==1 else 'max',K=K,C0=C0,B0=B0,S=S,C=C,B=B,score=score,bound=bound,status=opt.status,gap=opt.mip_gap,sec=sec,peakMB=getattr(info,'peak_wset',info.rss)/1e6,witness=' '.join(map(str,pos[w]))))
    print(sid,scope,'timeouts',sum(r['status'] for r in hits),'sec',sum(r['sec'] for r in hits),flush=True)
    return hits
def toys():
    import itertools
    rng=np.random.default_rng(9823)
    for k in range(32):
        i,j=np.indices((4,3)).reshape(2,-1)
        obj=rng.integers(-2,3,len(i))
        c,h=rng.random((2,len(i)))
        h-=.5
        C=sum(c[[0,4,8]])
        B=abs(sum(h[[0,4,8]]))
        vals=[sum(obj[w]) for jj in itertools.permutations(range(4),3) for w in [np.array(jj)*3+np.arange(3)] if sum(c[w])<=C+1e-10 and abs(sum(h[w]))<=B+1e-10]
        for s in [-1,1]:
            opt=solver(i,j,3,c,h,C,B,s*obj)
            assert opt.success and np.isclose(opt.fun,min(np.array(vals)*s))
    print('64 toy endpoints passed')
if __name__=='__main__':
    print('scipy',sp.__version__,'HiGHS',[_core.HIGHS_VERSION_MAJOR,_core.HIGHS_VERSION_MINOR,_core.HIGHS_VERSION_PATCH])
    toys()
    f=pd.read_csv(root/'edges.csv',float_precision='round_trip')
    tasks=[(sid,s,g if s=='open' else g[g.fixed==1]) for sid,g in sorted(f.groupby('sid'),key=lambda t:-len(t[1])) for s in ('open','fixed')]
    with ProcessPoolExecutor(6) as pool:
        tables=list(pool.map(task,tasks))
    pd.DataFrame(sum(tables,[])).to_csv(root/'witness.csv',index=False)
