"""Offline reconstruction. Run in the repository's exp4 environment."""
import json, sys, math, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from exp4_hetero_agent_audit.config import CACHE_DIR, install_offline_network_guard, TIE_TOL
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.bipartite_graph import build_bipartite_graph
from exp4_hetero_agent_audit.module_a_retrieval import score_conversation_queries_module_a
from exp4_hetero_agent_audit.operators import bfs_distances_from_seed, walk_profile
from exp4_hetero_agent_audit.matching import (build_utterance_feature_matrix, standardize_features_over_pool,
    compute_bipartite_wp_rank_z, match_single_probe_greedy, solve_optimal_bipartite_wp_matching)

def expected_rr(values,evidence):
    order=np.argsort(-values)
    hits=np.isin(order,evidence)
    j=np.argmax(hits)
    i=0
    while True:
        end=i+np.searchsorted(-values[order[i:]], -values[order[i]]+TIE_TOL,side='right')
        if end>j: break
        i=end
    m=end-i
    r=int(hits[i:end].sum())
    return sum(math.comb(m-k,r-1)/math.comb(m,r)/(i+k) for k in range(1,m-r+2))

def main():
    install_offline_network_guard()
    bundle=load_locomo10_verified()
    paths=[CACHE_DIR/'ner_primary.json',CACHE_DIR/'minilm_exp4_embeddings.npz']
    ner=json.loads(paths[0].read_text(encoding='utf8'))['conversations']
    with np.load(paths[1],allow_pickle=False) as data:
        lookup=dict(zip(data['texts'].tolist(),data['embeddings'].astype(float)))
    out={'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'groups':[]}
    for sig,lbl in zip(bundle.signals,bundle.labels):
        sid=sig.sample_id
        print(sid,flush=True)
        g=build_bipartite_graph(sid,ner[sid]['utterance_mentions'],weight_mode='tf')
        n=g.n_utt
        inv=1/np.sqrt(np.maximum(g.deg_w,1))
        scores=score_conversation_queries_module_a(sig,g,ner[sid]['question_mentions'],lookup,
                                                  utterance_mode='primary',seed_strategy='S1')
        suites=('heterogeneous_operational','original_inspired')
        rows={s:[] for s in suites}
        group=dict(id=sid,rr=[],first=[],uniform=[],suites={})
        for qi,q in enumerate(lbl.qa_answerable):
            ev=q.evidence_turn_indices
            t=int(ev[0])
            neg=np.setdiff1d(np.arange(n),ev)
            record=scores[q.qa_uid]
            base=record['scores_utt']
            o=record['o_q']
            bfs=bfs_distances_from_seed(g,o)
            wp=walk_profile(g,o,L=3)[:n]
            z,hops=compute_bipartite_wp_rank_z(wp)
            assert hops==[1,3]
            a=np.zeros_like(o)
            v=o.copy()
            for _ in range(3):
                v=.85*inv*(g.W@(inv*v))
                a+=v
            methods=dict(G=base['graph_p'],One=.85*wp[:,0],Sym=a[:n],PPR=base['query_seeded_ppr'],
                         Rec=base['recv_norm_tau_utt'],Dense=base['dense_contextual'],Hybrid=base['hybrid_ppr'])
            np.testing.assert_allclose(methods['G'],methods['One']+.85**3*wp[:,2],atol=1e-14,rtol=0)
            group['rr'].append({k:expected_rr(x,ev) for k,x in methods.items()})
            group['first'].append({k:expected_rr(x,[t]) for k,x in methods.items()})
            group['uniform'].append({k:float(((x[t]-x[neg]>TIE_TOL)+.5*(abs(x[t]-x[neg])<=TIE_TOL)).mean()) for k,x in methods.items()})
            for s in suites:
                fz=standardize_features_over_pool(build_utterance_feature_matrix(sig,g,bfs,suite=s))
                rows[s].append((qi,t,neg,fz,bfs[:n],z,methods))
        for s in suites:
            group['suites'][s]={}
            for tau in (.50,.35,.25,.15):
                candidates=[match_single_probe_greedy(t,neg,f,b,z,wp_rank_caliper=tau)
                            for _,t,neg,f,b,z,_ in rows[s]]
                idx=[i for i,m in enumerate(candidates) if m['wp_ok']]
                for mb in ([True,False] if tau==.5 else [False]):
                    assign,_=solve_optimal_bipartite_wp_matching([candidates[i] for i in idx],n,mean_balance=mb)
                    selected=[]
                    for i,b in zip(idx,assign):
                        if b is None: continue
                        qi,t,neg,_,_,z,methods=rows[s][i]
                        cand=candidates[i]
                        js=cand['wp_feasible_negs']
                        assert np.all(np.isin(js,neg)) and b in js
                        selected.append(dict(q=qi,ref=int(b),js=js.tolist(),cost=cand['wp_feasible_l2_joint'].tolist(),
                                             z=z[t].tolist(),dz=(z[t]-z[js]).tolist(),
                                             gap={k:(x[t]-x[js]).tolist() for k,x in methods.items()}))
                    group['suites'][s]['MB' if mb else f'{tau:.2f}']=dict(feasible=len(idx),selected=selected)
                if s==suites[1] and tau==.5:
                    # Pairwise edge expansion only. Keep the primary query and negative anchors.
                    relaxed=[]
                    for r in group['suites'][suites[0]]['MB']['selected']:
                        i=r['q']
                        _,t,_,_,_,z,methods=rows[s][i]
                        cand=candidates[i]
                        js=cand['wp_feasible_negs']
                        assert set(r['js']).issubset(js)
                        relaxed.append(dict(q=i,ref=r['ref'],js=js.tolist(),cost=cand['wp_feasible_l2_joint'].tolist(),
                                            z=z[t].tolist(),dz=(z[t]-z[js]).tolist(),
                                            gap={k:(x[t]-x[js]).tolist() for k,x in methods.items()}))
                    group['relaxed']=relaxed
        out['groups'].append(group)
    (HERE/'edges.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False),encoding='utf8')
if __name__=='__main__':
    main()


