"""Private step. Use the original encoder, cached token inventory and a local output directory."""
from pathlib import Path
import sys, numpy as np
sys.path.insert(0,'.')
from exp4_hetero_agent_audit.config import install_offline_network_guard
from exp4_hetero_agent_audit.data_loader import load_locomo10_verified
from exp4_hetero_agent_audit.embeddings import FrozenMiniLMEncoder
def strip(u,mode):
    return u.text_for_mode(mode).removeprefix(f'[{u.session_date_time}] ')
def inputs(root):
    return load_locomo10_verified(root/'code/ivrc_r9/data/locomo10.json')
if __name__=='__main__':
    install_offline_network_guard()
    root,work=map(Path,sys.argv[1:])
    data=inputs(root)
    enc=FrozenMiniLMEncoder()
    old=np.load(root/'exp4_hetero_agent_audit/cache/minilm_exp4_embeddings.npz')
    raw=old['texts'].tolist()
    new=sorted(set(strip(u,m) for s in data.signals for u in s.utterances for m in ('primary','text_only')))
    for name,texts in [('on',raw),('off',new)]:
        X,tr=enc.encode(texts,batch_size=128)
        print(name,len(X),tr,flush=True)
        if name=='on':
            print('original max error',abs(X-old['embeddings']).max(),flush=True)
            np.testing.assert_allclose(X,old['embeddings'],rtol=0,atol=1e-6)
        else:
            np.savez(work/'off.npz',texts=texts,embeddings=X)
