"""Run in the raw working copy of 04_Experiments. Private intermediate files stay here."""
import sys,json,hashlib,datetime,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path.cwd()))
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.config import sha256_file
T=time.time()
text=[];idx={};rows=[]
def add(s,kind='p'):
    key=(kind,s)
    if key not in idx:
        idx[key]=len(text)
        text.append(key)
    return idx[key]
def stamp(s):return datetime.datetime.strptime(s,'%Y/%m/%d (%a) %H:%M')
def record(scope,group,uid,q,docs,target,late=None):
    assert len(target)>0 and len(target)<len(docs)
    rows.append(dict(ds=scope,group=group,uid=uid,q=add(q,'q'),docs=[add('\n'.join(doc)) for doc in docs],
                     y=sorted(set(target)),count=[len(doc) for doc in docs],late=late or 0))
b=load_locomo10_verified()
for a,l in zip(b.signals,b.labels):
    ids=sorted(set(t.session_num for t in a.utterances))
    docs=[[t.speaker+': '+t.raw_text for t in a.utterances if t.session_num==s] for s in ids]
    for y in l.qa_answerable:
        record('LC',a.sample_id,y.qa_uid,a.questions[y.qa_index].question_text,docs,
               [ids.index(a.utterances[i].session_num) for i in y.evidence_turn_indices])
path=Path('longmemeval_s_cleaned.json')
assert sha256_file(path)=='d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
for a in json.loads(path.read_text(encoding='utf8')):
    uid=a['question_id']
    ids=a['haystack_session_ids']
    if uid.endswith('_abs') or len(set(ids))!=len(ids):continue
    ts=list(map(stamp,a['haystack_dates']))
    order=sorted(range(len(ids)),key=ts.__getitem__)
    docs=[[t['role']+': '+t['content'] for t in a['haystack_sessions'][j]] for j in order]
    target=[order.index(ids.index(s)) for s in a['answer_session_ids']]
    late=sum(t>stamp(a['question_date']) for t in ts)
    record('LM',uid,uid,a['question'],docs,target,late)
    n=len(ids)-late
    if max(target)<n:record('LT',uid,uid,a['question'],docs[:n],target)
assert len({r['uid'] for r in rows if r['ds']!='LT'})==1994
for ds in ['LC','LM','LT']:
    z=[r for r in rows if r['ds']==ds]
    print(ds,len(z),len({j for r in z for j in r['docs']}),sum(len(r['y'])>1 for r in z),sum(len(r['docs']) for r in z))
    if ds=='LT':
        assert {r['uid'] for r in z}=={r['uid'] for r in rows if r['ds']=='LM' and max(r['y'])<len(r['docs'])-r['late']}
    else:
        assert len(z)=={'LC':1536,'LM':458}[ds]
# Check message content alone as well as role-prefixed strings.
def bare(s):return ' '.join(' '.join(line.partition(': ')[2] for line in s.split('\n')).lower().split())
sets=[]
for ds in ['LC','LM']:
    z=[r for r in rows if r['ds']==ds]
    sets.append(({r['q'] for r in z},{j for r in z for j in r['docs']},{bare(text[j][1]) for r in z for j in r['docs']}))
print('cross-corpus query, document, stripped lowercased document overlap',[len(u&v) for u,v in zip(*sets)])
print('LC repeated query texts',1536-len(sets[0][0]),'LC duplicates across groups',sum(len({r['group'] for r in rows if r['ds']=='LC' and r['q']==q})>1 for q in sets[0][0]))
Path('neural_inputs.json').write_text(json.dumps(dict(rows=rows,text=text),ensure_ascii=False),encoding='utf8')
print('private text records',len(text),'seconds',time.time()-T)
