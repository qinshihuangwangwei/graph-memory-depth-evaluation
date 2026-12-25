"""Exploratory seed change. Keep the primary evaluation edges and all raw dialogue queries fixed."""
import sys,json,itertools
from pathlib import Path
import numpy as np
from collect import (HERE,CACHE_DIR,install_offline_network_guard,load_locomo10_verified,build_bipartite_graph,
                     score_conversation_queries_module_a,expected_rr)
from replay import bounds,credit

def summarize(groups):
    totals={}
    flips=np.array(list(itertools.product([-1,1],repeat=len(groups))))
    for seed in ['S1','S2']:
        g=[x[seed] for x in groups]
        n=sum(x['n'] for x in g)
        fields=['G','Rec','PPR','One','Hybrid','Dense','empty','degenerate']
        result={k:float(sum(x[k] for x in g)/n) for k in fields}
        v=np.array([x['Rec']-x['G'] for x in g])
        result['delta']=v.sum()/n
        result['n_negative']=int(sum(v<0))
        result['flip_p']=float(np.mean(abs(flips@v)>=abs(v.sum())-1e-12))
        result['contrast_margins']={k:(np.sum([x['contrast'][k] for x in g],axis=0)/757).tolist() for k in ['One-G','Dense-G']}
        totals[seed]=result
    return totals

def main():
    install_offline_network_guard()
    bundle=load_locomo10_verified()
    ner=json.loads((CACHE_DIR/'ner_primary.json').read_text(encoding='utf8'))['conversations']
    with np.load(CACHE_DIR/'minilm_exp4_embeddings.npz',allow_pickle=False) as data:
        lookup=dict(zip(data['texts'].tolist(),data['embeddings'].astype(float)))
    groups=[]
    archive=json.loads((HERE/'edges.json').read_text())['groups']
    for sig,lbl,anchor in zip(bundle.signals,bundle.labels,archive,strict=True):
        sid=sig.sample_id
        assert sid==anchor['id']
        g=build_bipartite_graph(sid,ner[sid]['utterance_mentions'],weight_mode='tf')
        group=dict(id=sid)
        rows=anchor['suites']['heterogeneous_operational']['MB']['selected']
        for seed in ['S1','S2']:
            sc=score_conversation_queries_module_a(sig,g,ner[sid]['question_mentions'],lookup,
                                                  utterance_mode='primary',seed_strategy=seed)
            all_scores=[]
            totals=dict(empty=0,degenerate=0,n=len(lbl.qa_answerable))
            for qi,q in enumerate(lbl.qa_answerable):
                entry=sc[q.qa_uid]
                v=entry['scores_utt']
                x=dict(G=v['graph_p'],One=.85*(g.P_T@entry['o_q'])[:g.n_utt],Rec=v['recv_norm_tau_utt'],
                       PPR=v['query_seeded_ppr'],Hybrid=v['hybrid_ppr'],Dense=v['dense_contextual'])
                totals['empty']+=int(not entry['o_q'].any())
                totals['degenerate']+=int(np.ptp(x['G'])<=1e-12)
                for k,a in x.items():
                    r=expected_rr(a,q.evidence_turn_indices)
                    if seed=='S1': assert abs(r-anchor['rr'][qi][k])<1e-12
                    totals[k]=totals.get(k,0.)+r
                all_scores.append(x)
            i=np.repeat(np.arange(len(rows)),[len(r['js']) for r in rows])
            j=np.concatenate([r['js'] for r in rows])
            ref=j==np.array([r['ref'] for r in rows])[i]
            y={}
            for key in ['G','One','Dense']:
                gap=[]
                for r in rows:
                    a=all_scores[r['q']][key]
                    t=lbl.qa_answerable[r['q']].evidence_turn_indices[0]
                    gap.extend(a[t]-a[r['js']])
                y[key]=credit(np.array(gap))
            totals['contrast']={}
            for key in ['One','Dense']:
                val=y[key]-y['G']
                l,h=bounds(i,j,val,len(rows))
                totals['contrast'][key+'-G']=[l,float(val[ref].sum()),h]
            group[seed]=totals
        groups.append(group)
    totals=summarize(groups)
    print(totals)
    (HERE/'linking.json').write_text(json.dumps(dict(summary=totals,groups=groups),indent=2))

if __name__=='__main__':
    main()
