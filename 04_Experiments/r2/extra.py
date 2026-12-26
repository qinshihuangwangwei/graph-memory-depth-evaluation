"""Statistical probes of the old controls and the rewired hybrids."""
from support_stats import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest
def topotest():
    rows=load(out/'topodata.json')
    doc=np.array([p[0] for p in rows])
    data=np.array([p[2] for p in rows])
    ans=[];diagnostics=[]
    for columns in [[0,1,2,3,4],[0],[1],[2],[3],[4],[0,2,3,4],[0,1]]:
        for control in (2,1):
            x=data[:,:,columns]
            wins=np.zeros(len(doc))
            for d in sorted(set(doc)):
                train=x[doc!=d]
                X=np.vstack([train[:,0],train[:,control]])
                scaler=StandardScaler().fit(X)
                clf=LogisticRegression(C=1.,max_iter=500).fit(scaler.transform(X),np.repeat([1,0],len(train)))
                scores=[clf.predict_proba(scaler.transform(x[doc==d,k]))[:,1] for k in [0,1]]
                delta=scores[0]-scores[1]
                wins[doc==d]=np.where(abs(delta)<=1e-12,.5,delta>0)
                if len(columns)==5:
                    diagnostics.append(dict(doc=d,control=control,**dict(zip(['freq','distance','degree','weight','bfs'],clf.coef_[0]))))
            if control==2 and len(columns)==5:
                y=load(Path('Neurocomputing/results/exp3_g38/exp3_g38_summary.json'))['datasets']['gutenberg_b']['matched_wp_050_L3']['topo_log']
                for d in set(doc):assert sum(wins[doc==d])==y['cluster_win_sums'][d]
            ans.append(dict(features=' '.join(map(str,columns)),train=control,win=wins.mean(),**summarize(doc,wins-.5)))
    save(diagnostics,'coefficients')
    print(save(ans,'topo').round(5).to_string(index=False))
    z=pd.read_csv(out/'arm1.csv')
    results=[]
    for k,d in z.groupby(['arm','op']):
        u=d.win[d.win!=.5]
        if len(u):
            b=binomtest(sum(u==1),len(u))
            lo,hi=b.proportion_ci()
            results.append(dict(arm=k[0],operator=k[1],resolved=len(u),wins=sum(u==1),lo=lo,hi=hi,p=b.pvalue))
    save(results,'strict')
def hybrid():
    raw=load(out/'hybrid.json')
    old=load(base/'exp3_g38_probes.json')['probes_by_dataset']
    assert set(raw)==set(old)
    rows=[]
    for key,r in raw.items():
        z=[p for p in old[key] if p['wp_ok']]
        for model in ['tfidf','minilm']:
            s=np.array([p[model][0] for p in r])
            ref=np.array([p['wins_wp']['hybrid_'+model] for p in z])
            np.testing.assert_array_equal(s,[p['wins_wp']['sem_'+model] for p in z])
            x=np.array([p[model][1] for p in r])
            rows.append(dict(name=key,encoder=model,observed=ref.mean(),old3=np.mean([p['wins_wp']['hybrid_'+model+'_rewired'] for p in z]),mean_credit=x.mean(),ensemble=np.mean([p[model][2] for p in r]),**summarize([p['doc'] for p in z],ref-x.mean(1))))
    q=pd.DataFrame(rows);q['holm8']=holm(q.p)
    print(save(q,'hybrid').round(5).to_string(index=False))
if __name__=='__main__':
    import sys
    if '--hybrid' not in sys.argv:topotest()
    if '--topo' not in sys.argv:hybrid()

