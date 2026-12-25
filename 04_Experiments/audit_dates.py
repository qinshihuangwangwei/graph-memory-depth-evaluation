"""Cross-check time ordering against parsed timestamps for all LongMemEval-S indices."""
from long_eval import read
from datetime import datetime
from pathlib import Path
import json,time
start=time.perf_counter()
def stamp(s):
    return datetime.strptime(s,"%Y/%m/%d (%a) %H:%M")
n=late=slots=total=0
rows=json.loads(Path('long.json').read_text())
for a,r in zip(read(),rows,strict=True):
    d=list(map(stamp,a['haystack_dates']))
    qt=stamp(a['question_date'])
    count=sum(t>qt for t in d)
    assert a['question_id']==r['q']
    assert count==r['future'] and (d!=sorted(d))==r['unsorted']
    total+=1
    if r['status']=='ok':
        n+=1
        late+=int(count>0)
        slots+=count
assert (total,n,late,slots)==(500,458,68,1273)
print("Parsed dates agree with all saved order and future flags",total,n,late,slots,"seconds",time.perf_counter()-start)
