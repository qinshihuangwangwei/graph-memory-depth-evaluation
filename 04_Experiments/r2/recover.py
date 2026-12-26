"""Private reconstruction of the full turn matching frame, before any selection."""
from encode import *
import json,time,hashlib,csv
from shared import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from exp4_hetero_agent_audit.operators import score_ppr,score_recv_norm_tau
def lookup(p,e5=False):
    with np.load(p) as d:
        return {(k.split(': ',1)[1] if e5 else k):v for k,v in zip(d['texts'].tolist(),d['embeddings'].astype(float))}
def load():
    install_offline_network_guard()
    root,work=map(Path,sys.argv[1:3])
    cache=root/'exp4_hetero_agent_audit/cache'
    archive=json.loads((A/'edges.json').read_text())
    for k,sha in archive['sha256'].items():assert hashlib.sha256((cache/k).read_bytes()).hexdigest()==sha
    data=inputs(root)
    look=lookup(cache/'minilm_exp4_embeddings.npz')
    off=lookup(work/'off.npz')
    alt=lookup(root/'e5.npz',True)
    ner={m:json.loads((cache/('ner_'+m+'.json')).read_text(encoding='utf8'))['conversations'] for m in ['primary','text_only']}
    return zip(data.signals,data.labels,archive['groups'],strict=True),look,off,alt,ner
def graph(sig,ner,mode,method,emb):
    sid=sig.sample_id
    m=ner[mode][sid]
    g=build_bipartite_graph(sid,m['utterance_mentions'],weight_mode='tf')
    s=score_conversation_queries_module_a(sig,g,m['question_mentions'],emb,utterance_mode=mode,seed_strategy=method)
    return g,s
def recover():
    bundle,look,off,alt,ner=load()
    pairs=[p for p in csv.DictReader(open('new/pairs.csv')) if p['scope']=='fixed' and p['design'] in ('G','H')]
    ids={(p['design'],p['uid']):p for p in pairs}
    edges=[];frame=[];card=[]
    for sig,lbl,group in bundle:
        sid=sig.sample_id
        assert sid==group['id']
        g,sc=graph(sig,ner,'primary','S1',look)
        n=g.n_utt
        U=np.stack([off[strip(u,'primary')] for u in sig.utterances])
        V=np.stack([alt[u.text_for_mode()] for u in sig.utterances])
        Q={q.qa_uid:q.question_text for q in sig.questions}
        rows=ref(group)
        start=time.perf_counter()
        for i,q in enumerate(lbl.qa_answerable):
            ev=q.evidence_turn_indices
            t=int(ev[0])
            assert t==min(ev)
            uid=q.qa_uid
            x=sc[uid];o=x['o_q']
            w=walk_profile(g,o,L=3)[:n]
            z,hops=compute_bipartite_wp_rank_z(w)
            assert hops==[1,3]
            bfs=bfs_distances_from_seed(g,o)
            f=standardize_features_over_pool(build_utterance_feature_matrix(sig,g,bfs,suite='heterogeneous_operational'))
            neg=np.setdiff1d(np.arange(n),ev)
            m=match_single_probe_greedy(t,neg,f,bfs,z,wp_rank_caliper=.50)
            js=m['wp_feasible_negs']
            cost=m['wp_feasible_l2_joint']
            h=m['wp_feasible_delta_wp_mean']
            assert not set(ev)&set(js)
            frame.append(dict(sid=sid,uid=uid,i=i,t=t,category=q.category,image=q.evidence_image_stratum,evidence=' '.join(map(str,ev)),degree=len(js),fixed=int(i in rows)))
            vals=dict(G=x['scores_utt']['graph_p'],One=.85*w[:,0],Dense=x['scores_utt']['dense_contextual'],NoTime=U@look[Q[uid]],E5=V@alt[Q[uid]])
            if i in rows:
                r=rows[i]
                assert r['js']==js.tolist()
                np.testing.assert_allclose(cost,r['cost'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(z[t]-z[js],r['dz'],rtol=0,atol=1e-12)
                for k in ('G','One','Dense'):np.testing.assert_allclose(vals[k][t]-vals[k][js],r['gap'][k],rtol=0,atol=1e-12)
                for rule in ('G','H'):
                    p=ids[rule,uid]
                    assert int(p['t'])==t and int(p['i'])==i and sid==p['sid'] and int(p['b']) in js
                    if rule=='H':assert r['ref']==int(p['b'])
            for j,b in enumerate(js):
                edges.append(dict(sid=sid,i=i,uid=uid,t=t,b=b,category=q.category,fixed=int(i in rows),
                    D=int(i in rows and b==int(ids['G',uid]['b'])),H=int(i in rows and b==int(ids['H',uid]['b'])),
                    c=cost[j],h=h[j],one_t=vals['One'][t],one_b=vals['One'][b],**{k:v[t]-v[b] for k,v in vals.items()}))
        a=[r for r in edges if r['sid']==sid]
        M=csr_matrix((np.ones(len(a)),([r['i'] for r in a],[r['b'] for r in a])),shape=(len(lbl.qa_answerable),n))
        K=sum(maximum_bipartite_matching(M,perm_type='column')>=0)
        assert K==len(rows)
        card.append(dict(sid=sid,n=M.shape[0],feasible=sum(M.getnnz(1)>0),edges=M.nnz,K=K,sec=time.perf_counter()-start))
        print(card[-1],flush=True)
    assert len(ids)==2*sum(r['fixed'] for r in frame)
    for name,d in [('frame',frame),('edges',edges),('cardinality',card)]:dump('r2/out/'+name,d)
if __name__=='__main__':recover()
