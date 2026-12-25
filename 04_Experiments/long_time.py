from long_eval import *
from datetime import datetime
def stamp(t):return datetime.strptime(t,'%Y/%m/%d (%a) %H:%M')
rows=[]
for a in read():
 if a['question_id'].endswith('_abs'):continue
 ids=a['haystack_session_ids']
 for regime in ['dedup','dated']:
    b=a.copy()
    idx=[i for i,s in enumerate(ids) if ids.index(s)==i and (regime=='dedup' or stamp(a['haystack_dates'][i])<=stamp(a['question_date']))]
    for k in ('haystack_dates','haystack_session_ids','haystack_sessions'):b[k]=[a[k][i] for i in idx]
    y=study(b)
    y.update(regime=regime,removed=len(ids)-len(idx),missing=len(set(a['answer_session_ids'])-set(b['haystack_session_ids'])))
    rows.append(y)
Path('long_extra.json').write_text(json.dumps(rows))
for regime in ['dedup','dated']:
 sub=[r for r in rows if r['regime']==regime and r['status']=='ok']
 print(regime,len(sub),sum(x['removed'] for x in sub),{k:np.mean([r['rr'][k] for r in sub]) for k in sub[0]['rr']})
 w=[r for r in sub if 'walk' in r]
 print(len(w),np.mean([r['walk']['OG'] for r in w],axis=0),np.mean([r['unif']['OG'] for r in w]))
