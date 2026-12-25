"""Offline checks from 04_Experiments. Requires Python 3.13 analysis environment."""
import itertools,os,subprocess,sys,shutil,tempfile,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
N=ROOT/'new'
A=ROOT/'revision_work/NC_integrated/analysis'
assert __debug__
f=pd.read_csv(N/'profile.csv',float_precision='round_trip')
h=f[f.chosen==1]
assert len(h)==757 and len(f)==2008 and h.G.sum()==396.5
assert (h.G==h.J).sum()==751
assert np.all(np.where(abs(f.gap)<=1e-12,.5,f.gap>0)==f.G)
assert np.all(np.where(abs(f.h)<=1e-12,.5,f.h>0)==f.J)
g=h.groupby('sid').G.agg(['size','sum'])
u=g['sum']/g['size']
d=g['sum']-.5*g['size']
p=np.mean(abs(np.array(list(itertools.product([-1,1],repeat=len(d))))@d)>=abs(d.sum()))
c=h.G.mean()+np.array([-1,1])*t.ppf(.95,9)*np.linalg.norm(g['sum']-h.G.mean()*g['size'])*np.sqrt(10/9)/757
assert round(p,4)==.1367 and np.allclose(c,[.50046,.547096],atol=1e-6)
print('Reference, sign test, interval',h.G.mean(),p,c)
for k,expect in [('G',[.5066,.7517]),('OG',[-.1242,.0819]),('GJ',[-.0026,.0033])]:
 v=np.zeros(2)
 for sid,x in f.groupby('sid'):
    m=x.pivot(index='i',columns='b',values=k).to_numpy()
    for j,sgn in enumerate((1,-1)):
        a,b=linear_sum_assignment(np.where(np.isfinite(m),sgn*m,np.inf))
        v[j]+=m[a,b].sum()
 print(k,v/757)
 assert list(np.round(v/757,4))==expect
b=json.loads((A/'balanced.json').read_text())['heterogeneous_operational']['pooled']
assert list(np.round(b['G'],4))==[.5185,.5284] and list(np.round(b['One-G'],4))==[.0535,.0654]
q=pd.read_csv(N/'pairs.csv')
x=q[q.scope=='fixed']
assert (x.groupby('uid').size()==7).all() and x.uid.nunique()==757
assert np.allclose(x.groupby('design').OG.mean().loc[['G','H']].round(4),[-.0317,.0588])
x=q[q.scope=='refit']
assert (x.groupby('uid').size()==10).all() and x.uid.nunique()==178
z=pd.read_csv(N/'perturb.csv')
assert len(z)==757*4 and (np.diff(z[['gap','grouped','adjoint','visit','globalB']].values,axis=1)>=-1e-12).all()
for stem in ['long','long_extra']:
 rows=json.loads((N/(stem+'.json')).read_text())
 for r in rows:
    for k in ['walk','local']:
        if k not in r:continue
        y=r[k];w=np.array(y['diff'])
        assert y['OG']==[min(w),w[y['idx'].index(y['ref'])],max(w)]
 if stem=='long':
    v=[r['walk']['OG'] for r in rows if 'walk' in r]
    assert len(v)==210 and np.allclose(np.round(np.mean(v,axis=0),4),[-.0119,-.0071,-.0024])
subprocess.run([sys.executable,str(ROOT/'verify_new.py')],cwd=N,check=True)
print('PASS offline checks')
