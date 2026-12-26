"""Cluster summaries of all lists with a separate adversarial denominator."""
from audit import *
import sys
def report():
    results=[];diff=[]
    files=sorted(out.glob('lists_*.csv'))
    for p in files:
        scheme=p.stem[6:]
        f=pd.read_csv(p)
        primary=f[f.cat!=5]
        if scheme=='S1':
            t0=pd.read_csv('new/lists.csv').set_index('uid')
            for k in ('G','One','Dense','Rec'):
                v=primary[(primary.pool=='utt')&(primary.method==k)].set_index('uid').rr
                np.testing.assert_allclose(v.loc[t0.index],t0[k],atol=1e-10,rtol=0)
        if scheme=='E5':
            t0=pd.read_csv('new/lists.csv').set_index('uid')
            for k in ('G','One','Dense','Rec'):
                v=primary[(primary.pool=='utt')&(primary.method==k)].set_index('uid').rr
                np.testing.assert_allclose(v.loc[t0.index],t0[k+'5'],atol=1e-10,rtol=0)
        for label,z in [('primary',primary),('adversarial',f[f.cat==5]),*primary.groupby('cat'),*primary.groupby('img')]:
            summ=z.groupby(['method','pool']).agg(n=('uid','size'),rr=('rr','mean'),r5=('r5','mean'),ent5=('ent5','mean'),ent10=('ent10','mean')).reset_index()
            results.append(summ.assign(scheme=scheme,label=label))
            q=z[z.pool=='utt'].pivot(index=['uid','sid'],columns='method',values=['rr','r5'])
            for metric in ('rr','r5'):
                v=q[metric]
                pairs=[('G','One'),('Rec','G'),('Rec1','One'),('Rec','Rec1'),('RecPPR','PPR'),('InvSeed','G'),('Dense+PPR','Dense'),('Dense+G','Dense+One'),('Dense+Rec','Dense+G'),('Dense+G','Dense+BM25'),('Dense','G'),('NoTime','G'),('NoTime+PPR','NoTime'),('Third','G')]
                pairs.extend((k,k.replace('NoTime','Dense')) for k in v if k.startswith('NoTime') and 'BM0' not in k)
                pairs.append(('NoTime+BM0','Dense+BM25'))
                for a,b in pairs:
                    if a not in v or b not in v:continue
                    x=(v[a]-v[b]).groupby(level='sid').agg(['sum','size'])
                    diff.append(dict(scheme=scheme,label=label,metric=metric,first=a,second=b,n=len(v),**test(x['sum'].values,x['size'].values)))
    df=save(pd.concat(results),'metrics')
    d=save(diff,'contrasts')
    print(df.query("scheme=='S1' and label=='primary' and pool=='utt'")[['method','rr','r5']].round(5).to_string(index=False))
    print(d.query("scheme=='S1' and first=='NoTime' and second=='Dense' and metric=='rr'").round(5).to_string(index=False))
    print(d.query("scheme=='S1' and label=='unverified_caption_isolated' and first=='Dense+PPR'").round(5).to_string(index=False))
    assert set(x.stem[6:] for x in files)=={'S1','S2','S3','E5','textS1','textS2','offS3'}
if __name__=='__main__':report()

