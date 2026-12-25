from long_eval import *
from collections import Counter
import csv
rows=json.loads(Path('long.json').read_text())
f=Counter()
a=Counter()
qs=Counter()
indices=[]
out=[]
for x,r in zip(read(),rows,strict=True):
 assert x['question_id']==r['q']
 if r['status']!='ok':continue
 ids=x['haystack_session_ids']
 text=[tuple(t['content'] for t in s) for s in x['haystack_sessions']]
 keys=[hashlib.sha256(repr(t).encode('utf8')).hexdigest() for t in text]
 f.update(keys)
 a.update([keys[ids.index(t)] for t in x['answer_session_ids']])
 qs.update([x['question']])
 indices.append(keys)
 out.append(dict(q=r['q'],typ=r['typ'],multi=int(r['k']>1),late=r['future'],paired=int('walk' in r),**r['rr']))
print('questions,unique,slots,texts,repeatedTexts,answerSlots,distinctAnswers',len(indices),len(qs),sum(f.values()),len(f),sum(u>1 for u in f.values()),sum(a.values()),len(a))
print('histories with reused entries',sum(any(f[k]>1 for k in s) for s in indices))
print('multi, late, never-late',sum(x['multi'] for x in out),sum(x['late']>0 for x in out),sum(x['late']==0 for x in out))
with open('types.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]))
 w.writeheader();w.writerows(out)
for group in [out,[x for x in out if x['paired']]]:
 print(len(group),{k:np.mean([r[k] for r in group]) for k in ['G','One','Rec']})
