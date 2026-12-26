"""Optional local resource benchmark. No inference or model fitting."""
from pathlib import Path
import json,sys,time,csv,os
import numpy as np
sys.path.insert(0,'.')
sys.path.insert(0,'revision_work/NC_integrated/analysis')
from balanced import solve
from exp4_hetero_agent_audit.bipartite_graph import build_bipartite_graph
from exp4_hetero_agent_audit.null_models import init_overdispersed_unweighted_chains,rewire_bipartite_unweighted_mcmc
from exp4_hetero_agent_audit.config import install_offline_network_guard
def benchmark():
    install_offline_network_guard()
    root=Path(sys.argv[1])
    ner=json.loads((root/'exp4_hetero_agent_audit/cache/ner_primary.json').read_text())['conversations']
    data=json.loads(Path('revision_work/NC_integrated/analysis/edges.json').read_text())
    rows=[]
    for k,g in enumerate(data['groups']):
        sid=g['id']
        obs=g['suites']['heterogeneous_operational']['MB']['selected']
        m=build_bipartite_graph(sid,ner[sid]['utterance_mentions'],weight_mode='tf')
        rng=np.random.default_rng(93257+k)
        t=time.perf_counter()
        states,_=init_overdispersed_unweighted_chains(m,rng,n_chains=4)
        for j in range(4):
            states[j],_=rewire_bipartite_unweighted_mcmc(states[j],rng,swaps_factor=20)
        warm=time.perf_counter()-t
        t=time.perf_counter()
        for _ in range(4):
            for j in range(4):
                states[j],_=rewire_bipartite_unweighted_mcmc(states[j],rng,swaps_factor=5)
                assert (states[j].deg_unw==m.deg_unw).all()
                assert (states[j].deg_w[:m.n_utt]==m.deg_w[:m.n_utt]).all()
        step=(time.perf_counter()-t)/16
        t=time.perf_counter()
        size=sum(len(r['js']) for r in obs)
        # One suite and one budget. Benchmark the old 16-objective batch.
        ans=solve(obs,'both')
        sec=time.perf_counter()-t
        rows.append(dict(sid=sid,nodes=m.n_total,edges=m.B.nnz,warm4=warm,secondsPerTransition=step,rows=len(obs),edgesMILP=size,batch=2*len(ans),secondsMILP=sec))
        print(rows[-1],flush=True)
    with open('r2/out/runtime.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
if __name__=='__main__':benchmark()
