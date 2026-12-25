"""Compute assignment certificates from ranks, selection contrasts, and common book probes."""
import json
import numpy as np
from replay import HERE,credit,bounds

def report():
    groups=json.loads((HERE/'edges.json').read_text())['groups']
    out={}
    for s in groups[0]['suites']:
        result={}
        for setting in groups[0]['suites'][s]:
            checks=[]
            for g in groups:
                rows=g['suites'][s][setting]['selected']
                n=len(rows)
                i=np.repeat(np.arange(n),[len(r['js']) for r in rows])
                j=np.concatenate([r['js'] for r in rows])
                dz=np.concatenate([r['dz'] for r in rows])
                actual=credit(np.concatenate([r['gap']['G'] for r in rows]))
                # Equal rank means exact raw equality. Positive rank alone does not certify
                # clearing a positive tie tolerance. Validate strict cases from stored margins.
                pos=(dz.min(1)>=0)&(dz.max(1)>0)
                neg=(dz.max(1)<=0)&(dz.min(1)<0)
                tied=(dz==0).all(1)
                assert np.all(actual[tied]==.5)
                bad=np.sum(pos&(actual!=1))+np.sum(neg&(actual!=0))
                # A strict partial order can still fall inside the numerical tie band.
                assert not np.any((pos&(actual==0))|(neg&(actual==1)))
                near=(pos|neg)&(actual==.5)
                pos=pos&~near
                neg=neg&~near
                tied=tied|near
                lo=pos.astype(float)+.5*tied
                hi=1-neg.astype(float)-.5*tied
                ref=j==np.array([r['ref'] for r in rows])[i]
                checks.append([n,len(j),int(bad),sum(~(pos|neg|tied)),sum(ref&~(pos|neg|tied)),
                               bounds(i,j,lo,n)[0],bounds(i,j,hi,n)[1],lo[ref].sum(),hi[ref].sum()])
            v=np.sum(checks,axis=0)
            result[setting]=dict(counts=v[:5].tolist(),order_plus_tie_check=(v[5:]/v[0]).tolist())
        out[s]=result
    out['selection']={}
    for k in groups[0]['rr'][0]:
        def stats(g,section,all_q):
            rows=g['suites']['heterogeneous_operational']['MB']['selected']
            ix=range(len(g['rr'])) if all_q else [r['q'] for r in rows]
            return [g[section][i][k] for i in ix]
        out['selection'][k]=[float(np.mean([x for g in groups for x in stats(g,section,all_q)]))
                             for section in ('rr','first','uniform') for all_q in (True,False)]
    contrasts=[]
    for g in groups:
        rows=g['suites']['heterogeneous_operational']['MB']['selected']
        uniform=sum(g['uniform'][r['q']]['One']-g['uniform'][r['q']]['G'] for r in rows)
        matched=sum(float(credit(np.array(r['gap']['One']))[r['js'].index(r['ref'])]-
                          credit(np.array(r['gap']['G']))[r['js'].index(r['ref'])]) for r in rows)
        contrasts.append([len(rows),uniform,matched])
    v=np.array(contrasts)
    loco=(v[:,1:].sum(0)-v[:,1:])/(v[:,0].sum()-v[:,:1])
    out['one_minus_g']=dict(totals=contrasts,loco_min=loco.min(0).tolist(),loco_max=loco.max(0).tolist())
    books=json.loads((HERE/'books.json').read_text())
    out['common']={}
    for name in 'ABC':
        a,b=[{(fid,p['t']):p['win']['G'] for fid,doc in books[name+'_'+setting]['data'].items()
              for p in doc['retained']} for setting in ('compressed','spaced')]
        common=sorted(a.keys()&b.keys())
        out['common'][name]=[len(common)]+[np.mean([x[i] for i in common],axis=0).tolist() for x in [a,b]]
    (HERE/'diagnostics.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':
    report()

