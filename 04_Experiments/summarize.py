import pandas as pd,numpy as np,itertools,json
from scipy.stats import t
from pathlib import Path
rng=np.random.default_rng(20261221)
def read(n):return pd.read_csv(n+'.csv',float_precision='round_trip')
def write(n,r):pd.DataFrame(r).to_csv(n+'.csv',index=False)
def ci(x,p=.95):
 n=x['count'].values
 w=x['sum'].values
 g=len(n)
 u=w.sum()/n.sum()
 se=np.linalg.norm(w-u*n)*np.sqrt(g/(g-1))/n.sum()
 a=t.ppf((1+p)/2,g-1)*se
 return [u,u-a,u+a]
def fit(s,x):return x.groupby(s).agg(['sum','count'])
def interval(s,x):return ci(fit(s,x))[1:]
a=read('pairs')
b=read('witnesses')
c=read('lists')
f=read('profile')
h=a.query("design=='H' and scope=='native'")
assert h.G.sum()==396.5 and len(f)==2008
rows=[];sets=[]
for (scope,d),x in a.groupby(['scope','design']):
 assert len(x.uid.unique())==len(x) and not x.duplicated(['sid','b']).any()
 smd=[]
 for k in range(5):
    u,v=x['p'+str(k)],x['m'+str(k)]
    sd=np.sqrt((u.var()+v.var())/2)
    smd.append(abs(u.mean()-v.mean())/sd if sd else float(u.mean()!=v.mean())*np.inf if u.mean()!=v.mean() else 0)
 r=dict(scope=scope,design=d,n=len(x),retention=len(x)/1536,clusters=x.sid.nunique(),edges=x.edges.sum(),single=(x.edges==1).sum(),SMD=max(smd),h=x.h.mean(),absH=x.h.abs().mean(),dz1=x.dz1.mean(),dz3=x.dz3.mean(),abs1=x.dz1.abs().mean(),abs3=x.dz3.abs().mean())
 for m in ['G','One','OG','J','GJ','err','G5','One5','Dense','Dense5','APP']:
    r[m]=x[m].mean()
    r[m+'lo'],r[m+'hi']=interval(x.sid,x[m])
 for m,w in b[(b.scope==scope)&(b.design==d)].groupby('metric'):
    r[m+'min'],r[m+'max']=w.groupby('sign').total.sum().loc[[1,-1]]/len(x)
    assert r[m+'min']-1e-12<=r[m]<=r[m+'max']+1e-12
 rows.append(r)
 if scope=='native':
    sets.append(dict(name=d,overlap=len(set(x.uid)&set(h.uid)),only_here=len(set(x.uid)-set(h.uid)),only_H=len(set(h.uid)-set(x.uid))))
write('designs',rows);write('sets',sets)
write('reuse_summary',read('reuse').groupby('design')[['G','One']].mean().reset_index())
print('sets',sets)
for z in (f[f.chosen==1],f):
 print('proxy',len(z),z.GJ.mean(),z.err.mean(),(z.J==z.G).mean(),z.G.corr(z.J),z.h.corr(z.gap,method='spearman'))
print('QA',c.leak.sum(),c.overlap.sum(),(c.nev>1).sum())
for d,r in read('uniform_draws').groupby('scope'):
 u=r.groupby('draw')[['G','OG','n']].sum()
 print('injection',d, (u.OG/u.n).mean(),(u.G/u.n).mean(),(u.OG/u.n).std(),(u.OG>0).mean())
print('E5',read('E5_bounds').groupby(['name','sign']).total.sum()/785)
print('earliest',read('expected').groupby('scope')[['G','OG']].mean())
y=a.query("scope=='fixed'").pivot(index=['sid','i'],columns='design',values='OG').reset_index()
print('H-G shift',ci(fit(y.sid,y.H-y.G)))
print('changes',(y.H>y.G).sum(),(y.H<y.G).sum())
stats=[]
def details(name,s,v,null=0):
 x=fit(s,v)
 m,lo,hi=ci(x,.9)
 n=x['count'].values
 g=len(n)
 w=x['sum'].values
 d=w-null*n
 signs=np.array(list(itertools.product([-1,1],repeat=g)))
 p=np.mean(abs(signs@d)>=abs(d.sum())-1e-12)
 mc=(1+np.sum(abs(rng.choice([-1,1],(100000,g))@d)>=abs(d.sum())-1e-12))/100001
 mult=rng.multinomial(g,[1/g]*g,20000)
 boot=(mult@w)/(mult@n)
 b1,b2=np.quantile(boot,[.05,.95])
 wild=rng.choice(np.r_[np.sqrt([.5,1,1.5]),-np.sqrt([.5,1,1.5])],(49999,g))
 def student(z):
    return z.sum(axis=-1)/np.maximum(1e-15,np.linalg.norm(z-z.sum(axis=-1,keepdims=True)*n/n.sum(),axis=-1))
 wp=(1+(abs(student(wild*d))>=abs(student(d))-1e-12).sum())/50000
 loco=(w.sum()-w)/(n.sum()-n)
 stats.append(dict(metric=name,n=len(v),pooled=m,delta=m-null,equal=np.mean(w/n),median=np.median(w/n),locoMin=min(loco),locoMax=max(loco),lo90=lo,hi90=hi,bootLo90=b1,bootHi90=b2,p=p,mc=mc,webb=wp,lo95=ci(x)[1],hi95=ci(x)[2],**{'margin'+str(e):max(null-min(lo,b1),max(hi,b2)-null)<e for e in [.01,.025,.05,.075,.1]}))
details('H',h.sid,h.G,.5)
details('H-OG',h.sid,h.OG)
details('H minus G design OG',y.sid,y.H-y.G)
details('H-GJ',h.sid,h.GJ)
for m,l in [('One','G'),('Rec','G'),('Dense','G'),('One5','G5'),('Rec5','G5'),('Dense5','G5'),('APP','Dense'),('G5','G'),('Dense5','Dense')]:
 details(m+'-'+l,c.sid,c[m]-c[l])
p=np.array([r['p'] for r in stats])
for ix in (np.arange(4),np.arange(4,len(p))):
 j=ix[p[ix].argsort()]
 hval=np.minimum(1,np.maximum.accumulate(p[j]*np.arange(len(j),0,-1)))
 q=np.minimum(1,np.minimum.accumulate((p[j]*len(j)/np.arange(1,len(j)+1))[::-1])[::-1])
 for i,l,r in zip(j,hval,q):stats[i].update(Holm=l,BH=r)
print(stats[0])
write('inference',stats)
loo=[]
for sid in h.sid.unique():
 x=h[h.sid!=sid]
 loo.append(dict(removed=sid,**dict(zip(['mean','lo','hi'],ci(fit(x.sid,x.G),.90)))))
write('loco',loo)
pert=read('perturb')
rows=[]
for (L,e),x in pert.groupby(['depth','extra']):
 for group,z in [('all',x)]+list(x.groupby('id')):
    mask=z.gap>1e-12
    for k in ['gap','globalB','visit','adjoint','grouped','direct_ms','global_ms','visit_ms','adj_ms','peak_bytes','norm','nodes']:
        v=z[k];r=dict(depth=L,extra=e,sample=group,metric=k,n=len(z),nearZero=(~mask).sum(),mean=v.mean(),sd=v.std(),**{'p'+str(p):v.quantile(p/100) for p in (25,50,75,90,95)})
        if k in ('globalB','visit','adjoint','grouped'):
            r.update(slack=(v-z.gap).mean(),ratioOfMeans=v.mean()/z.gap.mean(),meanOfRatios=(v[mask]/z.gap[mask]).mean(),medianRatio=(v[mask]/z.gap[mask]).median(),equal=(abs(v-z.gap)<=1e-12).sum(),nearMean=v[~mask].mean())
        rows.append(r)
write('perturb_summary',rows)
print('grouped improved',[(key,(v.grouped<v.adjoint-1e-12).sum()) for key,v in pert.groupby(['depth','extra'])])
