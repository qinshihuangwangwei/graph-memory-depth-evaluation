import json,time,numpy as np
from pathlib import Path
from exp4_hetero_agent_audit.embeddings import FrozenMiniLMEncoder
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.config import CACHE_DIR
T=time.time()
enc=FrozenMiniLMEncoder(Path('.'),dict(zip(['config.json','vocab.txt','model.safetensors'],[
'5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f',
'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
'45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1'])),max_len=512,num_threads=4)
ner=json.loads((CACHE_DIR/'ner_primary.json').read_text(encoding='utf8'))['conversations']
d=set()
for sig in load_locomo10_verified().signals:
 m=ner[sig.sample_id]
 d.update('passage: '+u.text_for_mode() for u in sig.utterances)
 d.update('query: '+q.question_text for q in sig.questions)
 for batch in m['utterance_mentions']+list(m['question_mentions'].values()):
    d.update('query: '+x for x in batch)
d=sorted(d,key=lambda s:(len(s),s))
v,n=enc.encode(d,batch_size=32)
assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1)
np.savez('e5.npz',texts=d,embeddings=v)
print(v.shape,n,time.time()-T)
