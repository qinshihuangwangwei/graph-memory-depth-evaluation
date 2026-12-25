"""Generate the two conceptual figures and the linking sensitivity plot."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
base=Path(__file__).resolve().parent
out=base.parent/'paper'/'figures'
out.mkdir(parents=True,exist_ok=True)
ink='#183950'
gray='#526478'
line='#bbccd2'
blue='#245478'
green='#00776d'
orange='#b74923'
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.edgecolor':line,'text.color':ink,
                     'xtick.color':gray,'ytick.color':gray,'axes.labelcolor':ink})
def node(ax,x,y,name='',color=blue,r=.11):
    ax.add_patch(Circle((x,y),r,fc='white',ec=color,lw=1.6,zorder=4))
    ax.text(x,y,name,color=color,fontsize=10,ha='center',va='center',zorder=5)
def link(ax,start,end,color=line):
    ax.plot([start[0],end[0]],[start[1],end[1]],color=color,lw=1.65,zorder=1)
def drawtitle(a,t,c):
    a.axis('off')
    a.set(xlim=(0,2.4),ylim=(0,2.5),aspect='equal')
    a.text(0,2.32,t,color=c,weight='bold',fontsize=11)
    a.plot([0,2.35],[2.2,2.2],color=line,lw=.9)
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
fig,axs=plt.subplots(1,4,figsize=(10,2.7))
fig.subplots_adjust(wspace=.10,left=.01,right=.99,top=.99,bottom=.01)
for a,t,c in zip(axs,['1   Observe','2   Propagate','3   Select','4   Compare'],[blue,blue,green,orange]):
    drawtitle(a,t,c)
a=axs[0]
for j,x in enumerate(['a','u','c','v','b','v','c']):
    a.text(.15+.27*j,1.91,x,ha='center',va='center',color=ink)
a.text(2.19,1.91,'?',color=orange,weight='bold',va='center')
a.axvline(2.04,ymin=.40,ymax=.84,ls='--',color=orange)
a.bar(.15+.27*np.arange(7),[.0,.0,.0,.0,.0,.8,1],width=.17,color=[line]*5+[green]*2)
for p in a.patches: p.set_y(.77);p.set_height(p.get_height()*.84)
a.plot([.04,1.9],[.77,.77],color=line)
a.text(.04,.37,'Prefix before the probe\nRecent tokens seed a trace',va='center',fontsize=9)
a=axs[1]
ps=[(.2,1.5),(.94,1.84),(.94,1.1),(1.95,1.84),(1.95,1.1)]
for i,j in [(0,1),(0,2),(1,3),(2,4)]: link(a,ps[i],ps[j],green if i==1 else line)
for p,name in zip(ps,'cuvab'):node(a,*p,name,green if name in 'ca' else blue,.165)
a.text(.02,.37,'Walks from active nodes\ncontribute to each score',va='center',fontsize=9)
a=axs[2]
for j,(name,val,c) in enumerate([('u',1.61,gray),('a',1.30,green),('b',.79,blue)]):
    yy=1.87-.43*j
    a.barh(yy,val,left=.34,height=.22,color=c,alpha=.9)
    a.text(.1,yy,name,va='center',ha='center',color=c)
a.plot([.05,2.15],[1.87,1.87],lw=1.4,color=orange)
a.text(.02,.37,'Rank the eligible nodes\nA filter can exclude bridges',va='center',fontsize=9)
a=axs[3]
for x,y in [(1.78,1.91),(1.78,1.41),(1.78,.91)]:link(a,(.34,1.41),(x,y),orange if y==1.41 else line)
node(a,.34,1.41,'a',green,.18)
for j in range(3):node(a,1.78,1.91-.50*j,'$b_'+str(j+1)+'$',orange if j==1 else blue,.175)
a.text(.02,.37,'Choose a feasible negative\nRecord the paired win credit',va='center',fontsize=9)
save(fig,'stages')
fig,axs=plt.subplots(1,3,figsize=(9.8,3.6))
fig.subplots_adjust(wspace=.10,left=.01,right=.99,top=.99,bottom=.01)
for a,t,c in zip(axs,['(a)   Scoring inputs','(b)   Equality implications','(c)   Unequal branch degrees'],[blue,green,orange]):
    drawtitle(a,t,c)
a=axs[0]
for y,label in [(1.92,'Observed stream prefix'),(1.20,r'Graph $W_t$ and trace $o_t$'),(.48,r'Candidate scores $s_t(v)$')]:
    a.text(1.15,y,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.38',fc='#eef5f7',ec='none'))
for y in [1.92,1.2]:
    a.annotate('',xy=(1.15,y-.53),xytext=(1.15,y-.18),arrowprops=dict(arrowstyle='->',lw=1.5,color=blue))
a.text(1.15,.07,'Probe identity withheld',ha='center',fontsize=9,color=gray)
a=axs[1]
for y,label in [(1.92,'Trace-preserving symmetry'),(1.20,'Equal stable 1-WL colors'),(.48,'Equal hop probabilities')]:
    a.text(1.15,y,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.38',fc='#ecf6f3',ec='none'))
for y in [1.92,1.2]:a.text(1.15,y-.36,r'$\Downarrow$',color=green,va='center',ha='center',fontsize=15)
a.text(1.15,.07,'Converses can fail',ha='center',fontsize=9,color=gray)
a=axs[2]
ps=[(.23,1.32),(1,1.86),(1,.9),(2,1.86),(2,.9),(.57,.37),(1,.28),(1.43,.37)]
for i,j in [(0,1),(0,2),(1,3),(2,4),(2,5),(2,6),(2,7)]:link(a,ps[i],ps[j],green if j in [1,3] else orange)
for j,(p,name) in enumerate(zip(ps,['c',r'$u_a$',r'$u_b$','a','b','','',''])):
    node(a,*p,name,blue if j==0 else green if j in [1,3] else orange,.162 if j<5 else .072)
a.text(1.84,1.43,r'$p_2(a)>p_2(b)$',ha='center',fontsize=10)
a.text(1.18,.05,'Equal edge weights shown',ha='center',fontsize=9,color=gray)
save(fig,'structure')
d=json.loads((base/'linking.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(8.45,2.95),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(wspace=.42,left=.08,right=.98,bottom=.22,top=.78)
a=axs[0]
a.set_title('(a)   Full list by conversation',loc='left',weight='bold',fontsize=11,pad=18)
x=np.arange(10)
for key,c,l,off in [('S1',blue,'Neural',-.18),('S2',orange,'Lexical',.18)]:
    a.bar(x+off,[(g[key]['Rec']-g[key]['G'])/g[key]['n'] for g in d['groups']],.34,color=c,label=l)
a.set_xticks(x,[g['id'].split('-')[-1] for g in d['groups']],fontsize=8.8)
a.set(xlabel='Conversation ID',ylabel='MRR difference (Rec − G)')
a.axhline(0,lw=.8,color=gray)
a.legend(ncol=2,bbox_to_anchor=(.5,1.17),loc="upper center",frameon=False,fontsize=9)
a=axs[1]
a.set_title('(b)   Fixed paired comparisons',loc='left',weight='bold',fontsize=11,pad=18)
a.axvline(0,ls=':',lw=1,color=gray)
for k,key,c in [(1,'S1',blue),(0,'S2',orange)]:
    lo,m,hi=d['summary'][key]['contrast_margins']['One-G']
    a.plot([lo,hi],[k,k],c=c,lw=2.2,marker='|',ms=9)
    a.scatter(m,k,c=c,s=48)
    a.text(m,k+.16,f'{m:+.4f}',ha='center',fontsize=9,color=c)
a.set_yticks([0,1],['Lexical','Neural'])
a.set(xlim=(-.14,.104),ylim=(-.52,1.53),xlabel='Win-rate difference (One − G)')
a.spines['left'].set_visible(False)
a.tick_params(axis='y',length=0)
save(fig,'seed_sensitivity')

