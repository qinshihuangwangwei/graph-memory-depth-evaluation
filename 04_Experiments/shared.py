import sys,time,json,os,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,'revision_work/NC_integrated/analysis')
from collect import *
from replay import credit,bounds
from exp4_hetero_agent_audit.matching import solve_optimal_bipartite_wp_matching as solve
from exp4_hetero_agent_audit.operators import score_graph_p
SEED=20261221
A=Path('revision_work/NC_integrated/analysis')
def dump(name,rows):
 with open(name+'.csv','w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
def cases(e5=False):
 b=load_locomo10_verified()
 ner=json.loads((CACHE_DIR/'ner_primary.json').read_text(encoding='utf8'))['conversations']
 with np.load('e5.npz' if e5 else CACHE_DIR/'minilm_exp4_embeddings.npz') as data:
    lookup=dict(zip(data['texts'].tolist(),data['embeddings'].astype(float)))
 if e5:
    lookup={k.split(': ',1)[1]:v for k,v in lookup.items()}
 groups=json.loads((A/'edges.json').read_text())['groups']
 for sig,lbl,group in zip(b.signals,b.labels,groups):
    sid=sig.sample_id
    assert group['id']==sid
    m=ner[sid]
    g=build_bipartite_graph(sid,m['utterance_mentions'],weight_mode='tf')
    scores=score_conversation_queries_module_a(sig,g,m['question_mentions'],lookup,utterance_mode='primary',seed_strategy='S1')
    print(sid,time.time(),flush=True)
    yield sig,lbl,g,scores,group
def ref(group,key='MB'):
 return {r['q']:r for r in group['suites']['heterogeneous_operational'][key]['selected']}
from scipy.optimize import linear_sum_assignment
