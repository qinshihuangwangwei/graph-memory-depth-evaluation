"""Full-list controls. Rebuild only with the private data and caches."""
from recover import *
from scipy.stats import rankdata
from sklearn.feature_extraction.text import CountVectorizer
from scipy import sparse
from exp4_hetero_agent_audit.operators import zscore_on_pool
def bm25(U,Q):
    cv=CountVectorizer(token_pattern=r'(?u)\b\w+\b')
    x=cv.fit_transform(U).tocsr()
    df=(x>0).sum(0).A1
    idf=np.log((len(U)+1)/(df+.5))
    l=x.sum(1).A1
    co=x.tocoo()
    s=co.data*2.2/(co.data+1.2*(.25+.75*l[co.row]/l.mean()))*idf[co.col]
    b=sparse.csr_matrix((s,(co.row,co.col)),shape=x.shape)
    return dict(zip(Q,(cv.transform(Q.values())@b.T).toarray()))
def measure(x,ev,n,mask=None):
    ix=np.argsort(-x)
    if mask is not None:ix=ix[mask[ix]]
    v=-x[ix]
    hits=np.isin(ix,ev)
    first=hits.argmax()
    assert hits[first] and hits.sum()==len(ev)
    # Start a new block at each gap >tol and split chains relative to the block head.
    def block(j):
        a=np.flatnonzero(np.diff(v[:j+1])>1e-12)
        i=int(a[-1]+1) if len(a) else 0
        while True:
            end=int(np.searchsorted(v,v[i]+1e-12,side='right'))
            if end>j:return i,end
            i=end
    i,end=block(first)
    m=end-i
    r=int(hits[i:end].sum())
    if m==1:rr=1/(i+1)
    else:
        k=np.arange(1,m-r+2)
        prob=np.cumprod(np.r_[1.,1.-r/(m-k[:-1]+1)])*r/(m-k+1)
        rr=float(prob@(1/(i+k)))
    def top(y,k):
        l,u=block(k-1)
        return (y[:l].sum()+y[l:u].sum()*(k-l)/(u-l))
    return rr,top(hits,5)/len(ev),top(ix>=n,5)/5,top(ix>=n,10)/10
def main():
    bundle,look,off,alt,ner=load()
    for scheme in sys.argv[3:]:
        start=time.perf_counter()
        rows=[]
        # Re-open iterator for each independent scheme
        if scheme!=sys.argv[3]:bundle,look,off,alt,ner=load()
        mode='text_only' if scheme.startswith('text') else 'primary'
        method=scheme[-2:] if scheme[-2:] in ('S1','S2','S3') else 'S1'
        emb=alt if scheme=='E5' else look
        for sig,lbl,group in bundle:
            print(scheme,sig.sample_id,time.perf_counter()-start,flush=True)
            if scheme=="offS3":
                emb=dict(look)
                keys={u.text_for_mode(mode) for u in sig.utterances}
                assert not keys.intersection(q.question_text for q in sig.questions)
                for u in sig.utterances:emb[u.text_for_mode(mode)]=off[strip(u,mode)]
            g,sc=graph(sig,ner,mode,method,emb)
            Q={q.qa_uid:q.question_text for q in sig.questions}
            U=[strip(u,mode) for u in sig.utterances]
            X=np.stack([off[k] for k in U])
            lex=bm25([u.text_for_mode(mode) for u in sig.utterances],Q)
            lex0=bm25(U,Q)
            if scheme=='offS3':lex=lex0
            n=g.n_utt
            pool=np.arange(n)
            d=np.maximum(1,g.deg_w)
            root=np.sqrt(d)
            inv=1/root
            for qi,q in enumerate(lbl.qa_answerable+lbl.qa_adversarial_cat5):
                ev=q.evidence_turn_indices
                uid=q.qa_uid
                s=sc[uid]
                o=s['o_q']
                full=s['scores_full']
                G=full['graph_p']
                p=score_ppr(g,o)
                one=.85*(g.P_T@o)
                R=full['recv_norm_tau_utt']
                rec=lambda z:score_recv_norm_tau(g,o,a_precomputed=z)
                dense=s['scores_utt']['dense_contextual']
                vals=dict(One=one,G=G,Third=.85**3*walk_profile(g,o,L=3)[:,2],Rec1=rec(one),Rec=R,PPR=p,RecPPR=rec(p),DegPPR=p/d,
                          DegG=G/d,InvSeed=score_graph_p(g,o/d),Sym=inv*score_graph_p(g,root*o),
                          SymPPR=inv*score_ppr(g,root*o)*sum(root*o),Global=full['recv_norm_tau_global'],
                          Type=score_recv_norm_tau(g,o,a_precomputed=G,tau_scope='type_stratified'))
                values={k:x[:n] for k,x in vals.items()}
                def record(name,poolname,y,mask=None):
                    rr,r5,e5,e10=measure(y,ev,n,mask)
                    rows.append(dict(uid=uid,sid=sig.sample_id,cat=q.category,img=q.evidence_image_stratum,method=name,pool=poolname,rr=rr,r5=r5,ent5=e5,ent10=e10))
                if q.category!=5:
                    for k in ('G','PPR','Rec','DegG','Global','Type','One'):
                        record(k,'all',vals[k])
                        record(k,'exclude',vals[k],(o==0)|(np.arange(len(o))<n))
                settings=[('Dense',dense,lex[uid])]
                if scheme!='E5' and method!='S3':settings.append(('NoTime',X@look[Q[uid]],lex0[uid]))
                Z=lambda x:zscore_on_pool(x,pool)[0]
                RRF=lambda x:1/(60+rankdata(-x))
                for name,x,bm in settings:
                    values[name]=x
                    key='BM25' if name=='Dense' else 'BM0'
                    values[key]=bm
                    for m in (key,'One','G','PPR','Rec','Rec1','Third','BM25'):
                        v=values[m]
                        values[name+'+'+m]=(Z(x)+Z(v))/2
                        values[name+'~'+m]=RRF(x)+RRF(v)
                np.testing.assert_allclose(values['Dense+PPR'],s['scores_utt']['hybrid_ppr'],atol=1e-12)
                if scheme=='S1' and q.category!=5:
                    for k in ['G','Dense','One','PPR','Rec']:
                        assert abs(measure(values[k],ev,n)[0]-group['rr'][qi][k])<1e-10
                for k,v in values.items():record(k,'utt',v)
        dump('r2/out/lists_'+scheme,rows)
if __name__=='__main__':main()


