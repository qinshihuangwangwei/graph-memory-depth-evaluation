from shared import *
from time import perf_counter as now
import tracemalloc
def compare(P,o,a,b,swap,L):
 t=now()
 v=o.copy()
 s=np.zeros_like(o)
 for j in range(1,L+1):
    v=P.T@v
    s+=.85**j*v
 gap=abs(s[a]-s[b])
 direct=now()-t
 t=now()
 pi=np.arange(len(o))
 pi[a],pi[b]=b,a
 if swap:
    x,y=[i for i in range(4) if i not in (a,b)][:2]
    pi[x],pi[y]=y,x
 assert np.array_equal(o,o[pi])
 Q=P[pi,:][:,pi].tocsr()
 R=Q-P
 norm=abs(R).sum(axis=1).max()
 glob=norm*.5*o.sum()*sum(i*.85**i for i in range(1,L+1))
 tg=now()-t
 t=now()
 d=[]
 v=o.copy()
 visit=0.
 for j in range(L):
    w=R.T@v
    visit+=.5*sum(.85**i for i in range(j+1,L+1))*abs(w).sum()
    d.append(w)
    v=P.T@v
 tv=now()-t
 t=now()
 z=np.zeros_like(o)
 z[a],z[b]=1,-1
 B=0.
 signed=np.zeros_like(o)
 for k in range(L):
    for j in range(L-k):
        term=.5*.85**(k+j+1)*z*d[j]
        B+=abs(term).sum()
        signed+=term
    z=Q@z
 C=abs(signed).sum()
 tb=now()-t
 assert abs(signed.sum()-(s[b]-s[a]))<1e-12 and min(C-gap,B-C,visit-B,glob-visit)>-1e-12
 return dict(gap=gap,globalB=glob,visit=visit,adjoint=B,grouped=C,norm=norm,direct_ms=direct*1e3,global_ms=tg*1e3,visit_ms=(tg+tv)*1e3,adj_ms=(tg+tv+tb)*1e3)
def run():
 out=[]
 for sig,lbl,g,scores,group in cases():
    P=g.P_T.T.tocsr()
    for i,r in ref(group).items():
        q=lbl.qa_answerable[i]
        o=scores[q.qa_uid]['o_q']
        for L in [3,6]:
            for swap in [False,True]:
                par=(P,o,q.evidence_turn_indices[0],r['ref'],swap,L)
                y=compare(*par)
                if L==3:assert abs(y['gap']-abs(r['gap']['G'][r['js'].index(r['ref'])]))<1e-12
                tracemalloc.start()
                compare(*par)
                peak=tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                out.append(dict(id=sig.sample_id,q=i,depth=L,extra=int(swap),nodes=len(o),arcs=P.nnz,peak_bytes=peak,**y))
 dump('perturb',out)
if __name__=='__main__':run()

