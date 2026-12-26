"""Recompute from edge IDs without the solver, including all checks on the budget grid."""
from audit import *
from collections import Counter
def read(k):return pd.read_csv(out/(k+'.csv'),float_precision='round_trip')
def validate():
    e=read('edges')
    f=read('frame')
    a=read('witness')
    K=read('cardinality')
    print(K.sum(numeric_only=True),a[['sec','peakMB','gap','status']].agg(['max','sum']))
    assert not e.duplicated(['uid','b']).any()
    assert np.all(e.One==e.one_t-e.one_b)
    for sid,g in f.groupby('sid'):
        eligible=e[e.sid==sid]
        assert (g.degree.values==eligible.groupby('uid').size().reindex(g.uid,fill_value=0)).all()
        for r in g.itertuples():
            assert not set(map(int,r.evidence.split()))&set(eligible[eligible.uid==r.uid].b)
    for k in ('D','H'):
        B=e[e[k]==1]
        print(k,'zero',sum((B.one_t==0)&(B.one_b==0)),'same nonzero',sum((B.one_t!=0)&(B.One==0)),'near',sum((B.One!=0)&(abs(B.One)<=1e-12)))
    print(pd.crosstab(f.category,[f.degree>0,f.fixed]))
    save([dict(cat=c,total=len(g),feasible=sum(g.degree>0),fixed=g.fixed.sum(),retention=g.fixed.mean()) for c,g in f.groupby('category')],'coverage')
    items=list(e.itertuples())
    results=[]
    def credit(z):return 1 if z>1e-12 else 0 if z< -1e-12 else .5
    for r in a.itertuples():
        rows=[items[int(j)] for j in r.witness.split()]
        assert len(rows)==len(set(j.uid for j in rows))==len(set(j.b for j in rows))==r.K
        assert all(j.sid==r.sid for j in rows) and (r.scope=='open' or all(j.fixed for j in rows))
        score=sum(credit(getattr(j,r.goal))-(0 if r.goal=='G' else credit(j.G)) for j in rows)
        h=sum(j.h for j in rows)
        c=sum(j.c for j in rows)
        assert abs(h)<=r.B+1e-8 and c<=r.C+1e-8 and score==r.score
        assert r.status==0 and abs(score-r.bound)<1e-6 and r.gap<1e-7
        cc=Counter(j.category for j in rows)
        results.append(dict(cost=c,signed=h,absSum=abs(h),costAdd=c-r.C0,costFrac=c/r.C0-1,
            absAdd=abs(h)-r.B0,absFrac=abs(h)/r.B0-1 if r.B0 else None,absScaled=(abs(h)-r.B0)/r.S,
            new=sum(1-j.fixed for j in rows),**{'cat'+str(t):cc[t] for t in range(1,5)}))
    by=['scope','mode','slack','goal','side']
    z=pd.concat([a,pd.DataFrame(results)],axis=1)
    save(z.drop(columns='witness'),'composition')
    assert (z.groupby(by).sid.nunique()==len(K)).all()
    p=z.groupby(by)[['K','score','bound','cost','signed','absSum','new','cat1','cat2','cat3','cat4']].sum().reset_index()
    p['rate']=p.score/p.K
    assert (p.K==K.K.sum()).all()
    save(p,'bounds')
    v=z.set_index(['sid']+by).score.to_dict()
    for (sid,q,mode,s,k,t),x in v.items():
        direct=1 if t=='max' else -1
        def check(scope,mode,slack):
            assert (v[sid,scope,mode,slack,k,t]-x)*direct>=0
        check('open',mode,s)
        check(q,'free','free')
        if mode=='both':
            check(q,'mean',s)
            check(q,'cost',s)
        if mode!='free' and s!='5':check(q,mode,{'zero':'epsilon','epsilon':'1'}.get(s,str(int(s)+1) if s.isnumeric() else ''))
    legacy=json.load(open('revision_work/NC_integrated/analysis/balanced.json'))['heterogeneous_operational']['pooled']
    for row in p.query("scope=='fixed' and mode=='both' and slack=='epsilon'").itertuples():
        if row.goal in ['G','Dense','One']:
            assert np.isclose(row.rate,legacy['G' if row.goal=='G' else row.goal+'-G'][int(row.side=='max')])
    print(p[p.slack.isin(['free','epsilon','5','zero']) & p['mode'].isin(['both','free'])].pivot(index=['scope','mode','slack'],columns=['goal','side'],values='score').to_string())
    print('Verified',len(z),'local optima')
if __name__=='__main__':validate()
