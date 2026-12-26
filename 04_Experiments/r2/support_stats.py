from audit import *
from scipy.stats import wilcoxon
import re
base=Path('revision_work/NC_integrated/analysis')
def load(p):return json.loads(p.read_text())
def summarize(data,values):
    z=pd.DataFrame(dict(group=data,d=values)).groupby('group').d.agg(['sum','size'])
    s,n=z['sum'].values,z['size'].values
    if len(z)<=15:return dict(n=sum(n),groups=len(z),**test(s,n))
    rng=np.random.default_rng(20261221)
    extreme=sum(np.count_nonzero(abs(rng.choice([-1,1],(1000,len(s)))@s)>=abs(sum(s))-1e-12) for _ in range(100))
    return dict(n=sum(n),groups=len(z),**interval(s,n),p=(extreme+1)/100001,effective=sum(abs(s)>1e-12))
def synthetics():
    data=load(base/'coupling_grid.json')['by_seed']
    old=load(Path('results/synthetic/exp2_unified_stats.json'))['contrasts']
    source=Path('code/ivrc_r9/exp2_unified_stats.py').read_text()
    rows=[]
    idx=np.random.default_rng(20261201).integers(0,100,(10000,100))
    for name,record in old.items():
        line=next(s for s in source.splitlines() if '"'+name+'": paired_test' in s)
        a,b=[np.array(data[i][k]) for i,k in re.findall(r'per_cond\["(.*?)"\]\["(.*?)"\]',line)]
        diff=a-b
        stat,p=wilcoxon(diff)
        lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
        np.testing.assert_allclose([diff.mean(),p,lo,hi],[record['mean_diff'],record['wilcoxon_p'],*record['ci95']],atol=1e-13)
        rows.append(dict(name=name,n=len(diff),effective=sum(diff!=0),value=diff.mean(),lo=lo,hi=hi,W=stat,p=p))
    z=pd.DataFrame(rows)
    z['Holm']=holm(z.p);z['BH']=false_discovery_control(z.p)
    print(save(z,'s1').effective.tolist())
    rows=[]
    for k,g in data.items():
        diff=np.array(g['recv_tau_real'])-g['mech_real']-(np.array(g['recv_tau_full'])-g['mech_full'])
        lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
        rows.append(dict(k=k,mean=diff.mean(),lo=lo,hi=hi,nonzero=sum(diff!=0),p=wilcoxon(diff).pvalue if any(diff) else 1.))
    q=pd.DataFrame(rows);q['Holm']=holm(q.p)
    print(save(q,'interaction').round(6))
def families():
    data=load(Path('Neurocomputing/results/exp3_g38/exp3_g38_summary.json'))
    rows=[]
    for family,spec in data['multiplicity_families'].items():
        for key in spec['slices_included']:
            dataset=next(k for k in data['datasets'] if key.startswith(k+'_'))
            part=data['locomo_mean_balanced_wp']['full_with_replacement'] if key.endswith('mean_balanced') else data['datasets'][dataset][key[len(dataset)+1:]]
            for method in spec['methods_included']:
                x=part['methods'][method]
                r=x['multiplicity'][family]
                rows.append(dict(family=family,slice=key,method=method,p=x['primary_signflip_H0_sym']['p_two_sided'],
                    oldSliceHolm=r['within_slice_holm_signflip'],oldGlobalHolm=r['global_holm_p_signflip'],oldGlobalBH=r['global_bh_q_signflip']))
    q=pd.DataFrame(rows)
    for k,group in [('slice',['family','slice']),('global',['family'])]:
        q[k+'Holm']=q.groupby(group).p.transform(holm)
        q[k+'BH']=q.groupby(group).p.transform(false_discovery_control)
    for old,new in [('oldGlobalBH','globalBH'),('oldGlobalHolm','globalHolm'),('oldSliceHolm','sliceHolm')]:
        np.testing.assert_allclose(q[old],q[new])
    save(q,'families')
    print(q.groupby('family')[['sliceHolm','sliceBH','globalHolm','globalBH']].agg(lambda x:sum(x<.05)))
def prefixes():
    old=load(base/'prefix_draws.json')
    w=load(out/'weighted.json')
    probes=load(base/'exp3_g38_probes.json')['probes_by_dataset']
    rows=[]
    for k,a in old.items():
        z=[p for p in probes[k] if p['wp_ok']]
        assert len(z)==len(a)==len(w[k])
        for p,x,y in zip(z,a,w[k]):
            assert (x['doc'],x['t'],x['g'])==(y['doc'],y['t'],y['g'])==(p['doc'],p['t'],p['wins_wp']['graph_p'])
        for tag,group in [('permuted',a),('equal',w[k])]:
            win=lambda x:.5+.5*np.sign(x)*(np.abs(x)>1e-12)
            gaps=np.array([x['gaps'] for x in group])
            assert gaps.shape==(len(a),96)
            x=win(gaps)
            extra={}
            if tag=='equal':
                longer=np.array([r['longer'] for r in group])
                extra=dict(doubleCredit=win(longer[:,:,0]).mean(),doubleRetention=longer[:,:,2].mean(),maxDrift=max(r['drift'] for r in group),singleton=np.mean([r['singleton'] for r in group]))
            vals=np.array([r['g'] for r in group])
            rows.append(dict(dataset=k,variant=tag,G=vals.mean(),legacy3=np.mean([p['wins_wp']['graph_rewired'] for p in z]),credit=x.mean(),ensemble=win(gaps.mean(1)).mean(),MCSE=x.mean(0).std(ddof=1)/np.sqrt(96),
                **{d:np.mean([r[d] for r in group]) for d in ['retention','accept','drift']},**extra,
                **summarize([r['doc'] for r in group],vals-x.mean(1))))
    df=pd.DataFrame(rows);df['holm8']=holm(df.p)
    print(save(df,'prefix')[['dataset','variant','credit','delta','lo','hi','p','holm8','doubleCredit','doubleRetention']].round(5).to_string(index=False))
    books=load(base/'books.json')
    rows=[]
    for regime in 'ABC':
        c,s=[{(doc,p['t']):p['win']['G'][1] for doc,r in books[regime+'_'+v]['data'].items() for p in r['retained']} for v in ['compressed','spaced']]
        for name,g in [('compressed',c),('spaced',s)]:
            rows.append(dict(regime=regime,setting=name,**summarize([i[0] for i in g],np.array(list(g.values()))-.5)))
        ix=sorted(set(c)&set(s))
        rows.append(dict(regime=regime,setting='paired',**summarize([i[0] for i in ix],[s[i]-c[i] for i in ix])))
    df=pd.DataFrame(rows);df['holm9']=holm(df.p)
    print(save(df,'spacing').round(5).to_string(index=False))
if __name__=='__main__':
    synthetics()
    families()
    prefixes()

