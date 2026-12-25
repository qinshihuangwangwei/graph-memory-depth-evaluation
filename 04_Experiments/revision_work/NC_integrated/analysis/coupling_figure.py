"""Draw Experiment 2A and check the paired interactions for Experiment 2B."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from scipy.stats import wilcoxon
base=Path(__file__).resolve().parent
def read(name): return json.loads((base/(name+'.json')).read_text())
data=read('coupling_grid')
bridge=read('bridge_distances')
d=data['summary']
seeds=data['by_seed']
labels=[k for k in d if k!='DECOY']
pos=labels[1:]
x=np.array([float(k) for k in labels])
def val(k,name,field='mean'):return d[k][name][field]
def means(name):return np.array([val(k,name) for k in labels])
def maxima(key):
    score=np.array([seeds[k][key] for k in pos])
    return np.bincount(score.argmax(0),minlength=len(pos))
def tests():
    v={}
    for k,s in seeds.items():
        if k=='0.00':continue
        diff=(np.array(s['recv_real'])-s['mech_real'])-(np.array(s['recv_full'])-s['mech_full'])
        v[k]={'n_positive':int((diff>0).sum()),'p':float(wilcoxon(diff,zero_method='wilcox').pvalue)}
    largest=0
    for count,k in enumerate(sorted(v,key=lambda k:v[k]['p'])):
        largest=max(largest,v[k]['p']*(len(v)-count))
        v[k]['holm']=min(largest,1.)
    return v
stats=dict(interactions=tests(),peak_full=maxima('mech_full').tolist(),peak_filtered=maxima('recv_real').tolist())
(base/'grid_checks.json').write_text(json.dumps(stats,indent=2))
blue,teal,gold,brick,gray='#224c73','#007b6a','#c08712','#b3472b','#617688'
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b5c5ce','text.color':'#193445','axes.labelcolor':'#193445',
                     'xtick.color':'#344a5b','ytick.color':'#344a5b','axes.titleweight':'bold'})
fig,axes=plt.subplots(2,2,figsize=(9.9,6.6))
fig.subplots_adjust(left=.08,right=.98,top=.94,bottom=.10,wspace=.32,hspace=.54)
for ax in axes.ravel():
    ax.grid(axis='y',lw=.55,c='#d6dfe3')
    ax.set_axisbelow(True)
a,b,c,e=axes.ravel()
a.set_title('(a)   Retrieval with all nodes eligible',loc='left',fontsize=11)
for label,key,color,sty in [('Graph-P','mech_full',blue,'o-'),('PPR','ppr_full',teal,'s--'),('One hop','onestep_full',brick,'^-'),('Raw','onehop_raw_full',gold,'d:'),('PPMI-SVD','ppmi_full',gray,'x-')]:
    a.plot(x,means(key),sty,c=color,ms=4,lw=1.45,label=label)
    a.scatter(1.19,val('DECOY',key),c=color,s=17,marker=sty[0])
a.axvline(1.09,c=gray,lw=.8,ls=':')
a.set(xlim=(-.025,1.26),ylim=(-.015,.56),ylabel='Far recall at 5',xlabel=r'Bridge probability $\kappa$')
a.set_xticks([0,.25,.50,.75,1,1.19],['0','.25','.50','.75','1','Decoy'])
a.legend(loc='upper center',ncol=3,fontsize=8.4,frameon=False,handlelength=2,columnspacing=1.1)
b.set_title('(b)   Graph growth and bridge competition',loc='left',fontsize=11)
b.plot(x,means('size'),'o-',c=blue,ms=4)
b.set(xlim=(-.035,1.035),ylim=(60,255),xlabel=r'Bridge probability $\kappa$',ylabel='Mean prefix nodes')
b.yaxis.label.set_color(blue)
b.set_xticks([0,.25,.50,.75,1],['0','.25','.50','.75','1'])
bb=b.twinx()
bb.plot(x,100*means('bridge_share'),'s--',ms=4,c=brick)
bb.set(ylim=(0,79),ylabel='Bridge share in top five (%)')
bb.spines['right'].set_visible(True)
bb.yaxis.label.set_color(brick)
bb.text(.97,43,'37.9%',ha='right',color=brick)
b.text(.995,242,'233',ha='right',color=blue)
c.set_title('(c)   Best coupling for each stream',loc='left',fontsize=11)
j=np.arange(len(pos))
for key,off,name,col in [('mech_full',-.2,'Graph-P, all nodes',blue),('recv_real',.2,'Receiver division, events',teal)]:
    bars=c.bar(j+off,maxima(key),width=.39,label=name,color=col)
    c.bar_label(bars,fontsize=8,padding=1)
c.set_xticks(j,[s.lstrip('0') for s in pos],fontsize=8.8)
c.set(xlabel=r'First maximizing positive $\kappa$',ylabel='Number of streams',ylim=(0,max(max(maxima(k)) for k in ['mech_full','recv_real'])*1.43))
c.legend(loc='upper left',frameon=False,fontsize=8.7)
e.set_title('(d)   Reach in the shared-bridge control',loc='left',fontsize=11)
for key,off,name,col in [('2',-.19,'Two-step design',blue),('3',.19,'Three-step design',teal)]:
    v=bridge[key]['reach']+[0]
    bars=e.bar(np.arange(4)+off,v,width=.36,label=name,color=col)
    e.bar_label(bars,labels=[f'{z:.3f}' if z else '0' for z in v],padding=2,fontsize=8)
e.set_xticks(range(4),['≤ 1 hop','≤ 2 hops','≤ 3 hops','Top five'],fontsize=9)
e.set(ylim=(0,1.37),ylabel='Fraction of far targets',xlabel='Reachability and Graph-P retrieval')
e.legend(loc='upper left',frameon=False,fontsize=8.5,ncol=2,handlelength=1.1,columnspacing=1.1)
out=base.parent/'paper'/'figures'
out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'coupling.pdf',bbox_inches='tight',pad_inches=.05)

