"""Selection check. Reads the externally supplied LoCoMo source and numerical row IDs."""
from collect import HERE,load_locomo10_verified
import json
import numpy as np
def main():
    groups=json.loads((HERE/'edges.json').read_text())['groups']
    study=load_locomo10_verified()
    out=[]
    for g,s,l in zip(groups,study.signals,study.labels,strict=True):
        assert g['id']==s.sample_id and len(l.qa_answerable)==len(g['rr'])
        keep={r['q'] for r in g['suites']['heterogeneous_operational']['MB']['selected']}
        for i,q in enumerate(l.qa_answerable):
            t=int(q.evidence_turn_indices[0])
            u=s.utterances[t]
            assert t==u.turn_idx
            out.append([i in keep,q.category,len(s.utterances)-t,u.word_count_raw])
    x=np.array(out)
    a=x[x[:,0]==1]; b=x[x[:,0]==0]
    assert (len(a),len(b))==(757,779)
    def moment(y):
        v=np.log1p(y[:,2:])
        return dict(n=len(y),categories=np.bincount(y[:,1].astype(int),minlength=5)[1:].tolist(),
                    mean=v.mean(0).tolist(),variance=v.var(0,ddof=1).tolist())
    kept=moment(a);dropped=moment(b)
    d=(np.array(kept['mean'])-dropped['mean'])/np.sqrt(.5*(np.array(kept['variance'])+dropped['variance']))
    assert np.allclose(d,[.5920813,-.2110644])
    obj=dict(features=['log1p_end_distance','log1p_word_count'],retained=kept,dropped=dropped,smd=d.tolist())
    print(obj)
    (HERE/'selection.json').write_text(json.dumps(obj,indent=2))
if __name__=='__main__': main()

