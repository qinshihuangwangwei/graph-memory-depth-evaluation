"""Caliper-only sensitivity. Dense rectangular assignment is an independent check of the sparse integer program."""
from audit import *
from scipy.optimize import linear_sum_assignment
def run():
    e=pd.read_csv(out/'edges.csv',float_precision='round_trip')
    rows=[]
    for sid,g in e.groupby('sid'):
        for scope,z in [('fixed',g[g.fixed==1]),('open',g)]:
            i,ii=pd.factorize(z.uid)
            j,jj=pd.factorize(z.b)
            K=int(z.H.sum())
            A=np.full((len(ii),len(jj)+len(ii)-K),np.inf)
            A[:,len(jj):]=0
            cred=lambda x:.5+(x>1e-12)*.5-(x< -1e-12)*.5
            for c in [0,1,2,3,4]:
                m=(z.category==c)|(c==0)
                for k in ['count','G','One','Dense','NoTime','E5']:
                    if k=='count':x=m.astype(int)
                    elif k=='G':x=m*cred(z.G)
                    else:x=m*(cred(z[k])-cred(z.G))
                    for side,sign in [('min',1),('max',-1)]:
                        A[i,j]=sign*x
                        a,b=linear_sum_assignment(A)
                        assert sum(b<len(jj))==K
                        pick=b[i]==j
                        assert pick.sum()==K and not z[pick].b.duplicated().any()
                        rows.append(dict(sid=sid,scope=scope,category=c,goal=k,side=side,n=sum(pick&m),score=x[pick].sum(),witness=' '.join(map(str,z[pick].index))))
    f=save(rows,'class_witness')
    s=f.groupby(['scope','category','goal','side'])[['n','score']].sum().reset_index()
    save(s,'classes')
    w=pd.read_csv(out/'bounds.csv')
    for x in w[w['mode']=='free'].itertuples():
        r=s[(s.scope==x.scope)&(s.category==0)&(s.goal==x.goal)&(s.side==x.side)]
        assert x.score==r.score.item()
    print(s[s.goal.isin(['count','Dense','NoTime'])].pivot(index=['scope','category'],columns=['goal','side'],values='score').to_string())
    print('Independent rectangular assignment agrees on all aggregate caliper extrema.')
if __name__=='__main__':run()
