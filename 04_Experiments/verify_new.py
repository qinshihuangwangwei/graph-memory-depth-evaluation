"""Check realizability, finite series, restart and optimization witnesses independently."""
import json,csv,itertools
from collections import Counter
from pathlib import Path
import numpy as np,sympy as S
def graph(text,nodes,h,beta=1):
 x=text.split()
 W=S.zeros(len(nodes))
 for u,v in zip(x,x[1:]):
    if u!=v:
        i,j=nodes.index(u),nodes.index(v)
        W[i,j]+=1;W[j,i]+=1
 dist=[x[::-1].index(u)+1 for u in nodes]
 o=S.Matrix([S.Rational(beta)**(d-1) if d<=h else 0 for d in dist])
 return W,o,dist
nodes='x1 x2 y1 y2 a b'.split()
W,o,dist=graph('y2 x1 a x2 y1 x2 y2 b y1 b y1 b y2 b y2 x2 a x2 a x2 a x1 y1 x2 y2',nodes,4)
assert W==S.Matrix([[0,0,1,1,2,0],[0,0,3,3,6,0],[1,3,0,0,0,4],[1,3,0,0,0,4],[2,6,0,0,0,0],[0,0,4,4,0,0]])
assert list(o)==[1,1,1,1,0,0]
print('T1 distances',dist,'degrees',list(W*S.ones(6,1)))
D=S.diag(*(W*S.ones(6,1)))
P=D.inv()*W
A=D**(-S.Rational(1,2))*W*D**(-S.Rational(1,2))
w=s=o
g=0
for j in range(1,25):
 w=P.T*w
 assert w[4]==w[5]
 if j<=3:
    s=(A*s).applyfunc(S.simplify)
    if j==1:assert S.simplify(s[4]-(S.sqrt(2)+S.sqrt(6))/4)==0 and s[5]==1
    g+=S.Rational(17,20)**j*(s[4]-s[5])
    print(j,s[4],s[5],S.simplify(g),float(g))
for tail in [1,5,400]:
 W,o,d=graph('c u a u c v b v f v c'+' c'*tail,'cuavbf',tail)
 assert d[2]-d[4]==4 and list(o)==[1,0,0,0,0,0] and sum(W)==20
 P=S.diag(*(W*S.ones(6,1))).inv()*W
 for m in range(1,11):
    w=(P.T)**(2*m)*o
    assert w[2]-w[4]==S.Rational(1,12)*S.Rational(7,12)**(m-1)
 print('T2',tail,d[2],d[4])
rng=np.random.default_rng(20261221)
for i in range(160):
 n=8
 P=rng.random((n,n))
 P[P<.4]=0
 P[0]=0
 P=P/np.where(P.sum(1)>0,P.sum(1),1)[:,None]
 o=rng.random(n)
 if i%2:o[1]=o[0]
 o/=o.sum()
 pi=np.r_[1,0,2:n]
 Q=P[pi,:][:,pi]
 c=np.eye(n)[0]-np.eye(n)[1]
 a=.85
 mp=np.linalg.matrix_power
 direct=sum(a**l*mp(P.T,l)@o for l in range(1,7))
 r=sum(a**l*(mp(Q.T,l)@(o[pi]-o)+sum(mp(Q.T,l-1-j)@(Q-P).T@mp(P.T,j)@o for j in range(l))) for l in range(1,7))
 assert np.max(abs(r-(direct[pi]-direct)))<1e-12
 P[P.sum(1)==0]=o
 Q=P[pi,:][:,pi]
 x=np.linalg.solve(np.eye(n)-a*P.T,(1-a)*o)
 z=np.linalg.solve(np.eye(n)-a*Q,c)
 assert abs((x[1]-x[0])-.5*z@((1-a)*(o[pi]-o)+a*(Q-P).T@x))<1e-12
print('160 finite and restart checks including dangling rows and asymmetric seeds')
rows=list(csv.DictReader(open('profile.csv')))
orig={(r['sid'],r['i']):float(r['OG']) for r in rows if int(r['chosen'])}
loss=[orig[r['sid'],r['i']]-float(r['OG']) for r in rows]
assert max(loss)==1 and sum(orig.values())==44.5
for k,v in json.loads(Path('radius.json').read_text()).items():
 sel=[rows[i] for i in v['selected']]
 assert len({(r['sid'],r['b']) for r in sel})==len(sel)==len(orig)==757
 assert {(r['sid'],r['i']) for r in sel}==set(orig)
 assert sum(1-int(r['chosen']) for r in sel)==v['changes']
 assert sum(float(r['OG'])*2 for r in sel)==v['doubleCredit']
 if k=='threshold-1':assert (v['changes'],v['doubleCredit'])==(45,-1)
print('45-edit certificate verified')
