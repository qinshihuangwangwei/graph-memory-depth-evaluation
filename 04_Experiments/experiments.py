from shared import *
from sklearn.feature_extraction.text import CountVectorizer
from scipy.optimize import linear_sum_assignment
from scipy import sparse
from collections import Counter
def scale(x):return (x-x.mean())/(x.std() or 1)
def bm25(sig):
 cv=CountVectorizer(token_pattern=r'(?u)\b\w+\b')
 x=cv.fit_transform(u.text_for_mode() for u in sig.utterances).tocsr()
 N=x.shape[0]
 df=(x>0).sum(0).A1
 idf=np.log((N+1)/(df+.5))
 l=x.sum(1).A1
 co=x.tocoo()
 s=co.data*2.2/(co.data+1.2*(.25+.75*l[co.row]/l.mean()))*idf[co.col]
 b=sparse.csr_matrix((s,(co.row,co.col)),shape=x.shape)
 return {q.qa_uid:scale((b@cv.transform([q.question_text]).T).toarray().ravel()) for q in sig.questions}
def data(g,sc,t,neg):
 o=sc['o_q']
 bfs=bfs_distances_from_seed(g,o)
 wp=walk_profile(g,o,L=3)[:g.n_utt]
 z,hops=compute_bipartite_wp_rank_z(wp)
 assert hops==[1,3]
 f=standardize_features_over_pool(build_utterance_feature_matrix(sig,g,bfs,suite='heterogeneous_operational'))
 rec=match_single_probe_greedy(t,neg,f,bfs,z)
 return f,z,bfs,rec
def mk(js,c,h):
 return dict(wp_feasible_negs=js,wp_feasible_l2_joint=c,wp_feasible_delta_wp_mean=h)
def assignment(src,n,name,rng):
 keys=[i for i,r in src.items() if len(r['wp_feasible_negs'])]
 if name=='A':
    for _ in range(50000):
        u=rng.permutation(n)[:len(keys)]
        if all(j in src[i]['wp_feasible_negs'] for i,j in zip(keys,u)):break
    else:raise RuntimeError('no injection')
 else:
    u,_=solve([src[i] for i in keys],n,mean_balance=name in ('H','H5'))
 a={i:int(j) for i,j in zip(keys,u) if j is not None}
 assert len(set(a.values()))==len(a)
 return a
def analyze(src,select,name,scope):
 sid=sig.sample_id
 ii=sorted(select)
 mat=np.full((len(ii),n),np.inf)
 allv={k:mat.copy() for k in ['G','OG','J','GJ','err']}
 for row,i in enumerate(ii):
    t,f,z,y,q=full[i]
    r=src[i]
    js=r['wp_feasible_negs']
    b=select[i]
    assert b in js
    h=(z[t]-z[js]).mean(1)
    val={k:credit(v[t]-v[js]) for k,v in y.items()}
    val['J']=credit(h)
    val['OG']=val['One']-val['G']
    val['GJ']=val['G']-val['J']
    val['err']=abs(val['GJ'])
    for k,M in allv.items():M[row,js]=val[k]
    j=list(js).index(b)
    rec=dict(sid=sid,scope=scope,design=name,i=i,uid=q.qa_uid,t=t,b=b,edges=len(js),h=h[j],dz1=z[t,0]-z[b,0],dz3=z[t,1]-z[b,1])
    rec.update({key+str(k):x for key,v in [('p',f[t]),('m',f[b])] for k,x in enumerate(v)})
    rec.update({k:v[j] for k,v in val.items()})
    pairs.append(rec)
    if name=='H' and scope=='native':
        for l,c in enumerate(js):
            edges.append(dict(sid=sid,i=i,b=c,chosen=int(c==b),h=h[l],gap=y['G'][t]-y['G'][c],**{k:v[l] for k,v in val.items()}))
 for k,M in allv.items():
    for sign in [1,-1]:
        V=np.where(np.isfinite(M),sign*M,np.inf)
        r,c=linear_sum_assignment(V)
        assert len(c)==len(ii) and np.isfinite(V[r,c]).all()
        witnesses.append(dict(sid=sid,scope=scope,design=name,metric=k,sign=sign,total=M[r,c].sum(),idx=' '.join(map(str,c))))
rng=np.random.default_rng(SEED)
pairs=[];edges=[];witnesses=[];lists=[];audit=[];blind=[];key=[];feas=[]
for (sig,lbl,g,sc,group),(_,_,_,alt,_) in zip(cases(),cases(True),strict=True):
 n=g.n_utt
 bm=bm25(sig)
 full={}
 src={k:{} for k in ['A','B','B+','C','D','E','F','G','H','I','H5']}
 h0=ref(group)
 for i,q in enumerate(lbl.qa_answerable):
    ev=q.evidence_turn_indices
    t=ev[0]
    neg=np.setdiff1d(np.arange(n),ev)
    s,a=sc[q.qa_uid],alt[q.qa_uid]
    f,z,bfs,r=data(g,s,t,neg)
    _,_,_,r5=data(g,a,t,neg)
    src['H5'][i]=r5
    x,x5=s['scores_utt'],a['scores_utt']
    seed=np.r_[x['dense_contextual'],np.zeros(g.n_ent)]
    inv=(g.deg_w+1)**(-.5)
    v=seed.copy()
    for _ in range(10):
        y=inv*v
        v=.85*inv*(g.W@y+y)+.15*seed
    y=dict(G=x['graph_p'],One=.85*(g.P_T@s['o_q'])[:n],Dense=x['dense_contextual'],Rec=x['recv_norm_tau_utt'],APP=v[:n],
           G5=x5['graph_p'],One5=.85*(g.P_T@a['o_q'])[:n],Dense5=x5['dense_contextual'],Rec5=x5['recv_norm_tau_utt'])
    full[i]=t,f,z,y,q
    rr={k:expected_rr(val,ev) for k,val in y.items()}
    assert abs(rr['G']-group['rr'][i]['G'])<1e-12
    lists.append(dict(sid=sig.sample_id,i=i,uid=q.qa_uid,nev=len(ev),leak=q.post_ev_exact_answer_leak,overlap=q.query_contains_exact_answer,post=q.post_ev_turn_frac,**rr))
    df=f[t]-f[neg]
    dz=z[t]-z[neg]
    b=bm[q.qa_uid]
    d=scale(y['Dense5'])
    extras=np.column_stack([b[t]-b[neg],d[t]-d[neg],dz])
    local=(abs(df).max(1)<=.45)&(bfs[neg]==bfs[t])
    strict=local&(abs(df[:,1])<=.35)&(abs(df[:,3])<=.25)
    for name,cols in dict(A=[],B=[],C=[0],D=[1],E=[2],F=[3],I=[0,1],**{'B+':[]}).items():
        m=np.ones(len(neg),bool) if name in ('A','I') else local.copy() if name=='B' else strict.copy()
        if cols:m&=(abs(extras[:,cols])<=.5).all(1)
        cost=np.sqrt((0 if name in ('A','I') else (df**2).sum(1))+(extras[:,cols]**2).sum(1))
        src[name][i]=mk(neg[m],cost[m],dz[m].mean(1))
    src['G'][i]=src['H'][i]=r
    if i in h0:
        assert r['wp_feasible_negs'].tolist()==h0[i]['js']
 raw={k:assignment(u,n,k,rng) for k,u in src.items()}
 for k,u in src.items():
    feas.append(dict(sid=sig.sample_id,design=k,nq=len(u),feasible=sum(len(x['wp_feasible_negs'])>0 for x in u.values()),all_edges=sum(len(x['wp_feasible_negs']) for x in u.values())))
 assert raw['H']=={i:r['ref'] for i,r in h0.items()}
 assert raw['G']=={i:r['ref'] for i,r in ref(group,'0.50').items()}
 common=set.intersection(*(set(raw[k]) for k in src if k!='H5'))
 for name,u in src.items():
    analyze(u,raw[name],name,'native')
    if name=='H5':continue
    analyze(u,{i:raw[name][i] for i in common},name,'subset')
    analyze(u,assignment({i:u[i] for i in sorted(common)},n,name,rng),name,'refit')
    if name in ('A','B','B+','E','F','G','H'):
        fixed={i:u[i] for i in h0}
        analyze(u,assignment(fixed,n,name,rng),name,'fixed')
        if name not in ('A','H'):
            reuse={i:int(x['wp_feasible_negs'][np.argmin(x['wp_feasible_l2_joint'])]) for i,x in fixed.items()}
            for i,j in reuse.items():
                t,f,z,y,q=full[i]
                audit.append(dict(sid=sig.sample_id,i=i,b=j,design=name,**{k:credit(np.array([v[t]-v[j]]))[0] for k,v in y.items()}))
 for i in rng.choice(list(h0),size=min(10,len(h0)),replace=False):
    t,f,z,y,q=full[i]
    rev=rng.integers(2)
    idx=[t,h0[i]['ref']][::1-2*rev]
    key.append(dict(code=len(key)+1,uid=q.qa_uid,positive='BA'[1-rev]))
    blind.append(dict(code=len(blind)+1,question=sig.questions[q.qa_index].question_text,A=sig.utterances[idx[0]].text_for_mode(),B=sig.utterances[idx[1]].text_for_mode(),label_A='',label_B='',note=''))
for name,out in [('pairs',pairs),('witnesses',witnesses),('profile',edges),('lists',lists),('reuse',audit),('blind_private',blind),('key_private',key),('eligibility',feas)]:dump(name,out)
print(len(pairs),len(edges),len(lists))
