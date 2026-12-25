import numpy as np, csv,json,time
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix,vstack
from pathlib import Path
t=time.time()
z=list(csv.DictReader(open('profile.csv')))
def indices(k):return np.unique([x['sid']+'_'+x[k] for x in z],return_inverse=True)[1]
i,j=indices('i'),indices('b')
N=i.max()+1
assert N==757
edit=np.array([1-int(x['chosen']) for x in z])
v=np.rint([2*float(x['OG']) for x in z]).astype(int)
assert sum(v[edit==0])==89
M=len(i)
def inc(g):return csr_matrix((np.ones(M),(g,np.arange(M))))
A=vstack([inc(i),inc(j),csr_matrix([edit,v])])
def solve(c,cap=N,threshold=N*2):
 lb=np.r_[np.ones(N),np.zeros(j.max()+1),-np.inf,-np.inf]
 ub=np.r_[np.ones(A.shape[0]-2),cap,threshold]
 res=milp(c,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),options={'mip_rel_gap':0.0})
 assert res.success and res.mip_gap==0
 b=np.rint(res.x).astype(int)
 assert ((A@b>=lb)&(A@b<=ub)).all() and abs(c@b-res.fun)<1e-7
 return dict(changes=int(edit@b),doubleCredit=int(v@b),objective=res.fun,dual=res.mip_dual_bound,selected=np.flatnonzero(b).tolist())
out={}
for goal in [0,-1]:
 r=solve(edit,threshold=goal)
 out['threshold'+str(goal)]=r
 print(goal,r['changes'],r['doubleCredit'])
for cap in sorted({0,10,20,30,40,50,75,100,150,250,757,*[r['changes']+d for r in out.values() for d in [-1,0]]}):
 r=solve(v,cap)
 out['budget'+str(cap)]=r
 print(cap,r['doubleCredit'])
Path('radius.json').write_text(json.dumps(out))
print(time.time()-t)
