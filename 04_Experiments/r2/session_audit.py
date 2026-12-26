"""Disagreements and ties for every saved seed and ensemble without fitting."""
from audit import *
def session():
    U=Path('unified')
    old=pd.read_csv(U/'results/networks.csv',dtype={'seed':str})
    ans=[]
    for ds in ('LC','LM','LT'):
        f=pd.read_csv(U/f'results/edges_{ds}.csv')
        for model in ('pred','hybrid','attention'):
            z=np.load(U/f'data/{model}_{ds}.npz',allow_pickle=False)['scores']
            if model=='pred':z=z.mean(axis=1)[:,:,1:]
            for seed,p in [('mean',z.mean(axis=0)),*zip(['211','307','401'],z)]:
                row=old[(old.ds==ds)&(old.model==model)&(old.seed==seed)].iloc[0]
                gap=p[f.i,:2,f.a]-p[f.i,:2,f.b]
                if model=='pred' and seed=='mean':
                    np.testing.assert_allclose(gap,f[['g1','g3']],rtol=0,atol=1e-12)
                for tol in [0,1e-12]:
                    x=np.where(abs(gap)<=tol,0,np.sign(gap)).astype(int)
                    for design in ['D','H']:
                        y=x[f[design].values==1]
                        a,b=y.T
                        d=(a-b)/2
                        if tol>0:assert d.sum()==row[design+'sum']
                        ans.append(dict(ds=ds,model=model,seed=seed,rule=design,tol=tol,n=len(d),oneTie=sum(a==0),threeTie=sum(b==0),both=sum((a==0)&(b==0)),disagree=sum(a!=b),up=sum(d>0),down=sum(d<0),net=d.sum()))
    s=save(ans,'session_ties')
    print(s[(s.seed=='mean')&(s.tol>0)].to_string(index=False))
    h=pd.read_csv(U/'results/turn.csv')
    for rule,g in h.groupby('design'):
        gap=g[[k for k in g if k.startswith(('g1_','g2_'))]].values.reshape(len(g),3,2).mean(1)
        d=np.where(abs(gap)<=1e-12,.5,gap>0)
        np.testing.assert_array_equal(d[:,0]-d[:,1],g.difference)
        print(rule,'transfer',g.difference.sum(),sum(g.difference!=0),np.sum(d==.5))
if __name__=='__main__':session()
