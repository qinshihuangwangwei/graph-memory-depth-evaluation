"""Additional architectures and graph deletion on the fixed W evaluation edges."""
from robust import load
from evaluate import O,R,write,credit,rr,read
import pandas as pd,numpy as np
def summarize(ds):
    f,p,total=load(ds)
    d=dict(np.load(O/f'{ds}.npz'))
    y=[np.flatnonzero(t) for t in d['y']]
    m=d['n']
    g=np.arange(len(m))[None,:]
    summary=[];predictions=[]
    def normalize(V):
        N=V.copy()
        for i,n in enumerate(m):N[i,:n]=(V[i,:n]-V[i,:n].mean())/max(V[i,:n].std(),1e-10)
        return N
    skip=(normalize(d['e5'])+normalize(d['bm']))/2
    rrskip=np.array([rr(row[:n],j) for row,n,j in zip(skip,m,y)])
    for model in ['pred','attention','hybrid']:
        z=np.load(O/f'{model}_{ds}.npz')['scores']
        if model=='pred':z=z.mean(1)[:,:,1:]
        for seed,a in [('mean',z.mean(0)),*zip(['211','307','401'],z)]:
            def result(scores):
                return np.array([rr(s[:n],j) for s,n,j in zip(scores,m,y)])
            v=np.stack([result(a[:,k]) for k in range(4)])
            diff=(a[f.i.to_numpy(),:,f.a.to_numpy()]-a[f.i.to_numpy(),:,f.b.to_numpy()])
            cr=credit(diff)
            q=cr[:,0]-cr[:,1]
            if model=='pred' and seed=='mean':assert np.array_equal(q,f.v)
            if seed=='mean':
                for i,s in enumerate(d['uid']):
                    predictions.append(dict(ds=ds,model=model,uid=s,group=d['group'][i],one=v[0,i],three=v[1,i],none1=v[2,i],none3=v[3,i],fusion=rrskip[i]))
            path=total(q)
            entry=dict(ds=ds,model=model,seed=seed,n=len(m),mrr1=v[0].mean(),mrr3=v[1].mean(),no1=v[2].mean(),no3=v[3].mean(),fusion=rrskip.mean(),lo=path.min(),hi=path.max())
            for mode in ['D','H','transfer']:
                sub=f[mode].to_numpy()==1
                entry[mode]=q[sub].mean()
                entry[mode+'sum']=q[sub].sum()
                entry[mode+'plus']=int(sum(q[sub]>0))
                entry[mode+'minus']=int(sum(q[sub]<0))
                entry[mode+'none']=(cr[sub,2]-cr[sub,3]).mean()
            entry['reversal']=int(entry['D']*entry['H']<0)
            summary.append(entry)
            if seed=='mean':print(ds,model,*np.round([entry[k] for k in ['mrr1','mrr3','no3','fusion','Dsum','Hsum','lo','hi']],6))
    return summary,predictions
if __name__=='__main__':
    rows=[];full=[]
    for ds in ['LC','LM','LT']:
        a,b=summarize(ds)
        rows+=a;full+=b
    write('networks',rows);write('network_rr',full)
    g=pd.DataFrame(full).query("ds=='LC'").groupby(['model','group'])[['one','three','none1','none3','fusion']].mean()
    g.to_csv(R/'group_MRR.csv')
    f=pd.read_csv(R/'turn.csv',float_precision='round_trip')
    assert (f.groupby('uid').size()==2).all()
    for seed in ['211','307','401']:
        f[seed]=credit(f['g1_'+seed].values)-credit(f['g2_'+seed].values)
    print('turn sums',f.groupby('design')[['old','difference','211','307','401']].sum())
    print('discordant turns',f.groupby('design').difference.value_counts())
    print('mean clusters',g.groupby('model').mean())
