"""Vector figures built entirely from replay outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
base=Path(__file__).resolve().parent
paper=base.parent/'paper'/'figures'
paper.mkdir(parents=True,exist_ok=True)
def load(name):
    return json.loads((base/(name+'.json')).read_text())
main,alt='heterogeneous_operational','original_inspired'
results=load('results')
both=load('balanced')
mean=load('mean')
dist=load('distance')
teal,blue,rust,gray='#00786c','#254c74','#b74724','#576474'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#b3bdc4','axes.labelcolor':'#233949',
                     'axes.titleweight':'bold','axes.titlesize':10.5,'xtick.color':gray,'ytick.color':'#213543'})
fig,axes=plt.subplots(1,3,figsize=(9.1,2.65),sharey=True)
for ax,key,title,zero in zip(axes,['G','One-G','Dense-G'],['A   Graph-P','B   One hop − Graph-P','C   Dense − Graph-P'],[.5,0,0]):
    ax.set_title(title,loc='left',pad=12)
    ax.axvline(zero,color=gray,ls=':',lw=1)
    for s,off,c,marker in [(main,.14,teal,'o'),(alt,-.14,blue,'s')]:
        v=results[s]['MB']['pooled'][key]
        for y,(l,h) in zip(range(3,-1,-1),[[v[0],v[-1]]]+[x[s]['pooled'][key] for x in [dist,mean,both]]):
            ax.plot([l,h],[y+off]*2,c=c,lw=2.5,solid_capstyle='round')
            ax.plot(v[2],y+off,marker,ms=5.5,color=c,mec='white',mew=.7,label=('With length' if s==main else 'Without length') if y==3 else None)
    ax.tick_params(axis='y',length=0,pad=9)
    ax.grid(axis='x',color='#e7ebee',lw=.55)
    ax.set_axisbelow(True)
    ax.set_yticks(range(4),['Both','Mean limit','Distance limit','Calipers only'])
    ax.set_ylim(-.5,3.55)
    ax.set_xticks([[.5,.6,.7,.8],[-.15,-.05,.05,.15],[-.1,0,.1,.2,.3,.4]][list(axes).index(ax)])
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.subplots_adjust(left=.14,right=.986,wspace=.25,bottom=.26,top=.83)
fig.savefig(paper/'assignment.pdf',bbox_inches='tight',pad_inches=.04)
fig,axes=plt.subplots(1,2,figsize=(8.9,3.1),gridspec_kw={'width_ratios':[1.1,1]})
a=results[main]['MB']
ax=axes[0]
rows=[r for g in load('edges')['groups'] for r in g['suites'][main]['MB']['selected']]
z=np.array([r['dz'][r['js'].index(r['ref'])] for r in rows])
gaps=np.array([r['gap']['G'][r['js'].index(r['ref'])] for r in rows])
ax.axvline(0,c=gray,lw=.7)
ax.axhline(0,c=gray,lw=.7)
ax.plot([-.5,.5],[.5,-.5],c=gray,ls=':',lw=1.)
for mask,c,m,label in [(gaps>1e-12,teal,'o','Win'),(gaps< -1e-12,rust,'x','Loss'),(abs(gaps)<=1e-12,blue,'s','Tie')]:
    ax.scatter(*z[mask].T,color=c,alpha=.72,s=13,label=label,marker=m,linewidths=.9)
ax.legend(loc='lower right',frameon=False,fontsize=8)
ax.set(xlabel='One-hop rank difference (SD)',ylabel='Three-hop rank difference (SD)',xlim=(-.53,.53),ylim=(-.53,.53))
ax.set_title('A   Reference pairs',loc='left',pad=9)
ax=axes[1]
ax.axvline(.5,c=gray,ls=':',lw=1)
for y,(key,v) in enumerate(reversed(a['dialogue'].items())):
    l,_,m,_,h=np.array(v['totals']['G'])/v['n']
    ax.plot([l,h],[y,y],lw=2.4,c=blue)
    ax.plot(m,y,'o',ms=5.8,mfc=rust,mec='white',mew=.7)
    ax.text(.955,y,str(v['n']),ha='right',va='center',fontsize=8.4)
ax.set_yticks(range(10),[s.split('-')[1] for s in reversed(a['dialogue'])])
ax.tick_params(axis='y',length=0)
ax.set(xlabel='Graph-P win rate',ylabel='Dialogue',xlim=(.32,.97))
ax.set_title('B   Caliper bounds by dialogue',loc='left',pad=9)
ax.text(.955,9.6,'n',ha='right',style='italic',fontsize=8.4)
fig.subplots_adjust(left=.09,right=.993,wspace=.34,bottom=.18,top=.87)
fig.savefig(paper/'pairs.pdf',bbox_inches='tight',pad_inches=.04)

