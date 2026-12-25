"""Reproduce all session comparisons with numeric archives. No private text or models required."""
import sys,time,json,math,csv,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.stats import rankdata
from envelope import pick,sweep,SCALE
O=Path(__file__).resolve().parent/'data'
R=O.parent/'results'
R.mkdir(exist_ok=True)
TOL=1e-12
def write(filename,rows):
    with (R/(filename+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def rr(v,ev):
    order=np.argsort(-v)
    hits=np.isin(order,ev)
    j=int(np.argmax(hits));i=0
    while i<=j:
        e=i+np.searchsorted(-v[order[i:]],-v[order[i]]+TOL,side='right')
        if e>j:break
        i=e
    n=e-i;k=int(hits[i:e].sum())
    return sum(math.comb(n-h,k-1)/math.comb(n,k)/(i+h) for h in range(1,n-k+2))
def zrank(v):
    z=rankdata(v,method='average')
    return (z-z.mean())/max(z.std(),1e-12)
def credit(g):return (g>TOL).astype(float)+.5*(abs(g)<=TOL)
def read(ds):
    d=dict(np.load(O/(ds+'.npz'),allow_pickle=False))
    p=np.load(O/f'pred_{ds}.npz')['scores']
    a=p.mean(axis=(0,1))
    scores={k:d[k] for k in ['bm','e5','w1','w3']}
    scores.update({k:a[:,j] for j,k in enumerate(['b0','one','three','empty1','empty3'])})
    contrasts={'neural':('one','three'),'delete':('empty1','empty3'),'walk':('w1','w3'),'dense3':('e5','three'),'graph3':('three','empty3')}
    for name,t in [(f'seed{s}',x) for s,x in zip([211,307,401],p.mean(1))]+([(f'fold{f}',x) for f,x in enumerate(p.mean(0))] if ds!='LC' else []):
        scores[name+'one']=t[:,1]
        scores[name+'three']=t[:,2]
        contrasts[name]=(name+'one',name+'three')
    return d,scores,contrasts
def build(ds,which='first'):
    d,scores,contrasts=read(ds)
    rows={k:[] for k in ['W','L','B','N']}
    lists=[];uall=[]
    for i,n in enumerate(d['n']):
        uid,grp=d['uid'][i],d['group'][i]
        sc={k:v[i,:n] for k,v in scores.items()}
        ev=np.flatnonzero(d['y'][i,:n]);a=ev[0 if which=='first' else -1]
        b=np.flatnonzero(d['y'][i,:n]==0)
        lists.append(dict(ds=ds,uid=uid,group=grp,count=n,positive=len(ev),**{k:rr(v,ev) for k,v in sc.items()}))
        dif={k:v[a]-v[b] for k,v in sc.items()}
        w={k:credit(u) for k,u in dif.items()}
        v={k:w[x]-w[y] for k,(x,y) in contrasts.items()}
        uall.append(dict(ds=ds,uid=uid,group=grp,**{k:x.mean() for k,x in v.items()}))
        loc=d['local'][i,a]-d['local'][i,b]
        active=(abs(loc).max(1)<=1.5)
        ranks={k:zrank(sc[k]) for k in ('w1','w3','one','three','bm')}
        for label,cols in [('W',['w1','w3']),('L',[]),('B',['bm']),('N',['one','three'])]:
            f=np.stack([ranks[k][a]-ranks[k][b] for k in (cols or ['w1','w3'])],1)
            ok=active & ((abs(f).max(1)<=.75) if cols else True)
            if not ok.any():continue
            h=f.mean(1)
            cost=np.sqrt((loc**2).sum(1)+((f**2).sum(1) if cols else 0))
            matrix=[v[k] for k in contrasts]+[w['one'],w['three'],abs(h)]
            r=dict(uid=uid,group=grp,a=int(a),b=b[ok],i=i,h=np.rint(h[ok]*SCALE).astype(int),
                   c=np.rint(cost[ok]*SCALE).astype(int),v=np.stack(matrix,1)[ok],g1=dif['one'][ok],g3=dif['three'][ok],
                   uniform=v['neural'].mean(),full=lists[-1]['one']-lists[-1]['three'],loc=loc[ok])
            rows[label].append(r)
    return lists,uall,rows,list(contrasts)
def analyze(ds,tag,rows,keys,transfer=None,retain=False):
    # h,c and half-credit sums must be exact. Report abs(h) separately.
    for r in rows:r['v'][:,-1]=np.abs(r['h'])
    rep,m,k,j=sweep(rows)
    n=len(rows)
    out=dict(ds=ds,design=tag,n=n,edges=sum(len(r['b']) for r in rows),single=sum(len(r['b'])==1 for r in rows),
             uniform=np.mean([r['uniform'] for r in rows]),full=np.mean([r['full'] for r in rows]),
             lo=sum(r['v'][:,0].min() for r in rows)/n,hi=sum(r['v'][:,0].max() for r in rows)/n,
             pathLo=m[:,2].min()/n,pathHi=m[:,2].max()/n,states=len(rep),theta=str(rep[j]),tilt=float(rep[j]))
    sel={}
    for mode,t in [('D',rep[k]),('H',rep[j]),('transfer',transfer if transfer is not None else rep[j])]:
        sel[mode]=idx=[pick(r,t) for r in rows]
        x=np.stack([r['v'][a] for r,a in zip(rows,idx)])
        out[mode+'h']=np.mean([r['h'][a] for r,a in zip(rows,idx)])/SCALE
        out[mode+'abs']=x[:,-1].mean()/SCALE
        out[mode+'cost']=np.mean([r['c'][a] for r,a in zip(rows,idx)])/SCALE
        out[mode+'bal']=abs(np.stack([r['loc'][a] for r,a in zip(rows,idx)]).mean(0)).max()
        for l,key in enumerate(keys+['yOne','yThree']):out[mode+'_'+key]=x[:,l].mean()
    flips=np.array([a!=b for a,b in zip(sel['D'],sel['H'])])
    change=[r['v'][b,0]-r['v'][a,0] for r,a,b in zip(rows,sel['D'],sel['H'])]
    out.update(changed=int(sum(flips)),up=sum(y>0 for y in change),down=sum(y<0 for y in change),
               shift=np.mean(change),reversal=int(out['D_neural']*out['H_neural']<0))
    if retain:
        path=[dict(t=str(t),theta=float(t),state='open' if z%2==0 else 'tie',h=m[z,0]/SCALE/n,cost=m[z,1]/SCALE/n,
                   **{name:m[z,l+2]/n for l,name in enumerate(keys)}) for z,t in enumerate(rep)]
        write('path_'+ds,path)
        pairs=[]
        for i,r in enumerate(rows):
            for a,b in enumerate(r['b']):
                pairs.append(dict(uid=r['uid'],group=r['group'],i=r['i'],a=r['a'],b=b,h=r['h'][a],c=r['c'][a],
                    v=r['v'][a,0],g1=r['g1'][a],g3=r['g3'][a],D=int(a==sel['D'][i]),H=int(a==sel['H'][i]),transfer=int(a==sel['transfer'][i])))
        write('edges_'+ds,pairs)
    return out,rep[j]
def main():
    start=time.time()
    full=[];uniform=[];results=[];loo=[];targets={};desc=[]
    for which in ['first','last']:
        for ds in ('LC','LM','LT'):
            lists,u,rows,keys=build(ds,which)
            if which=='first':
                full+=lists;uniform+=u
                desc.append(dict(ds=ds,n=len(u),**{k:np.mean([r[k] for r in lists]) for k in list(lists[0])[5:]},
                              U=np.mean([r['neural'] for r in u])))
            common=set.intersection(*[{r['uid'] for r in rs} for rs in rows.values()])
            for key,rs in rows.items():
                if which=='last' and key!='W':continue
                for subset in ([False,True] if which=='first' else [False]):
                    label=key+('_common' if subset else '')+('_last' if which=='last' else '')
                    use=[r for r in rs if not subset or r['uid'] in common]
                    if not use:continue
                    out,theta=analyze(ds,label,use,keys,targets.get(label),label=='W')
                    if ds=='LC':targets[label]=theta
                    results.append(out)
                    if label=='W' and ds=='LC':
                        for g in sorted(set(r['group'] for r in use)):
                            o,t=analyze(ds,g,[r for r in use if r['group']!=g],keys)
                            loo.append(o)
                    print(ds,label,out['n'],out['edges'],round(out['D_neural'],5),round(out['H_neural'],5),round(out['tilt'],5),flush=True)
    write('full',full);write('uniform',uniform);write('designs',results);write('loco',loo);write('mrr',desc)
    print('seconds',time.time()-start)
if __name__=='__main__':main()
