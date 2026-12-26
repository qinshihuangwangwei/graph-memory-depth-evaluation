"""Reconstruct regime B probes and the actual random training controls."""
from pathlib import Path
import sys,numpy as np,json
sys.path.insert(0,'code')
import ivrc_r9.exp3_g38_audit as m
base=Path(sys.argv[1])
emb,_=m.load_cached_embeddings(base/'minilm_vocab_cache_g38.npz')
texts,_=m.load_extended_gutenberg_tokens(base)
ctx=m._precompute_book_contexts(texts,ctx_win=10,max_scan=15000)
old=json.load(open('revision_work/NC_integrated/analysis/exp3_g38_probes.json'))['probes_by_dataset']['gutenberg_b']
rows=[]
for j,doc in enumerate(m.EXTENDED_CORPUS_FILES):
    items,vocab,raw,cut=m._extract_prefix_vocab_stream(texts[doc],vocab_prefix_len=5000,max_stream_len=1800,vocab_size=220)
    probes=[(p['t'],int(items[p['t']])) for p in old if p['doc']==doc]
    data,_=m._extract_probes_for_doc(doc_id=doc,items=items,vocab=vocab,E_tfidf=m._build_out_of_book_embeddings_fast(ctx,doc,vocab,dim=32),E_neu=m._embed_matrix_for_vocab(vocab,emb),window=10,h_trace=50,h_ref=20,n_swaps_factor=10,seed=31000+j,probes=probes)
    for p in data:
        if not p['caliper_ok']:continue
        a=p['ia'];ix=p['nidx'][p['valid_pos']]
        z=p['wp_z_full'][:,:3]
        f=p['fz']
        v=ix[(np.max(abs(z[ix]-z[a]),axis=1)<=.5)&(abs(f[ix,3]-f[a,3])<=.25)&(abs(f[ix,1]-f[a,1])<=.35)]
        if len(v):
            b=v[np.argmin(((f[v]-f[a])**2).sum(1)+((z[v]-z[a])**2).sum(1))]
            rows.append([doc,p['t'],p['feats'][[a,b,p['rand_neg']]].tolist()])
    print(j,len(rows),flush=True)
assert [(r[0],r[1]) for r in rows]==[(r['doc'],r['t']) for r in old if r['wp_ok']]
Path('r2/out/topodata.json').write_text(json.dumps(rows))
