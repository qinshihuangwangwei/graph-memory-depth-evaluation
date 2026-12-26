"""Numerical replay from historical results. Run from 04_Experiments."""
import itertools,json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t,false_discovery_control
out=Path('r2/out')
def save(rows,name):
    f=pd.DataFrame(rows)
    f.to_csv(out/(name+'.csv'),index=False)
    return f
def holm(p):
    p=np.array(p)
    j=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(p[j]*np.arange(len(j),0,-1)))[np.argsort(j)]
def interval(s,n):
    G=len(s)
    d=sum(s)/sum(n)
    half=t.ppf(.975,G-1)*np.linalg.norm(s-d*n)*np.sqrt(G/(G-1))/sum(n) if G>1 else np.nan
    return dict(delta=d,lo=d-half,hi=d+half)
def test(s,n):
    signs=np.array(list(itertools.product([-1,1],repeat=len(s))))
    hits=np.count_nonzero(abs(signs@s)>=abs(sum(s))-1e-12)
    return dict(**interval(s,n),pos=sum(s>0),neg=sum(s<0),zero=sum(s==0),effective=sum(s!=0),extreme=hits,patterns=len(signs),p=hits/len(signs))
def studies():
    a=json.load(open('exp4_hetero_agent_audit/results/exp4_full_results.json'))
    b=a['module_a_primary']
    rows=[]
    for metric in ('recall_at_5','mrr'):
        for name,r in b['confirmatory_c1'][metric].items():
            if not name.startswith('C1'):continue
            z=pd.DataFrame(r['per_cluster'])
            n=z.n_obs.to_numpy()
            y=test(z['mean'].to_numpy()*n,n)
            np.testing.assert_allclose([y['lo'],y['hi']],r['cr1_cluster_t']['ci95'])
            assert y['p']==r['sign_flip_primary']['p_two_sided_pooled']
            rows.append(dict(metric=metric,name=name[:3],zero_groups=' '.join(z.cluster_id[z['mean']==0]),**y,archived=r['holm_adjusted_p_flip']))
    f=pd.DataFrame(rows)
    f['Holm2']=f.groupby('metric').p.transform(holm)
    f['Holm4']=holm(f.p)
    f['BH4']=false_discovery_control(f.p)
    assert (f.archived==f.Holm2).all()
    print(save(f,'c1').to_string(index=False))
    rows=[]
    for seed,x in [('S1',b),*a['module_a_ablations'].items()]:
        if 'cat5_adversarial_segregated' not in x:continue
        for label,g in [('adversarial',x['cat5_adversarial_segregated']),*x['stratified_by_image_provenance'].items(),*x['stratified_by_category'].items()]:
            if not g:continue
            for metric in ('mrr','recall_at_5'):
                v=g['distractor_turn_'+metric] if label=='adversarial' else g[metric]['methods']
                for name,r in v.items():
                    rows.append(dict(scheme=seed,label=label,method=name,metric=metric,n=r['n_obs'],value=r['pooled_mean'],lo=r['cr1_cluster_t']['ci95'][0],hi=r['cr1_cluster_t']['ci95'][1]))
    save(rows,'strata')
def ties():
    groups=json.load(open('revision_work/NC_integrated/analysis/edges.json'))['groups']
    E={(g['id'],r['q']):r for g in groups for r in g['suites']['heterogeneous_operational']['MB']['selected']}
    P=pd.read_csv('new/pairs.csv',float_precision='round_trip')
    p=P[(P.scope=='fixed')&P.design.isin(['G','H'])]
    assert not p.duplicated(['sid','design','b']).any()
    records=[]
    for r in p.itertuples():
        x=E[r.sid,r.i]
        j=x['js'].index(r.b)
        assert len(x['js'])==r.edges and (r.design!='H' or x['ref']==r.b)
        assert np.allclose(x['dz'][j],[r.dz1,r.dz3],atol=1e-12,rtol=0)
        vals=[x['gap'][k][j] for k in ['One','G']]
        assert [.5+.5*np.sign(v)*(abs(v)>1e-12) for v in vals]==[r.One,r.G]
        records.append([r.sid,r.uid,r.i,r.t,r.b,'D' if r.design=='G' else 'H',*vals])
    z=pd.DataFrame(records,columns='group uid i a b rule g1 g3'.split())
    assert len(z)==2*len(E)
    results=[]
    for task in ('turn','LC','LM','LT'):
        if task!='turn':
            a=pd.read_csv('unified/results/edges_'+task+'.csv',float_precision='round_trip')
            z=pd.concat([a.loc[a[k]==1].assign(rule=k) for k in ['D','H']])
        a,b=[z[z.rule==k].sort_values('uid').reset_index(drop=True) for k in ('D','H')]
        assert a.uid.is_unique and a[['uid','i','group','a']].equals(b[['uid','i','group','a']])
        for tol in (0.,1e-12):
            u,v=[np.where(abs(y[['g1','g3']].values)<=tol,0,np.sign(y[['g1','g3']].values)).astype(int) for y in (a,b)]
            d,h=[(x[:,0]-x[:,1])/2 for x in (u,v)]
            state=(u[:,0]==0)*2+(v[:,0]==0)
            changed=(a.b!=b.b).to_numpy()
            assert np.all(d[~changed]==h[~changed])
            for g in ['all']+([] if task!='turn' else sorted(set(a.group))):
                for mode in (['all'] if g=='all' else ['only','omit']):
                    mask=np.ones(len(a),bool) if g=='all' else ((a.group==g).to_numpy()==(mode=='only'))
                    for j,k in enumerate(['neither','Honly','Donly','both','all']):
                        m=mask&(state==j) if j<4 else mask
                        row=dict(task=task,tol=tol,group=g,mode=mode,stratum=k,n=m.sum(),changed=changed[m].sum(),D=d[m].sum(),H=h[m].sum(),shift=(h-d)[m].sum(),variation=abs(h-d)[m].sum())
                        for key,x in [('D',u),('H',v)]:
                            tab=np.bincount(3*(x[m,0]+1)+x[m,1]+1,minlength=9)
                            row.update({key+i+l:c for (i,l),c in zip(itertools.product('LTW',repeat=2),tab)})
                            row[key+'disagree']=sum(x[m,0]!=x[m,1])
                        results.append(row)
    f=save(results,'ties')
    print(f[(f['mode']=='all')&(f.tol>0)&((f.task=='turn')|(f.stratum=='all'))].to_string(index=False))
if __name__=='__main__':
    studies()
    ties()

