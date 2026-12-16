import sys, time, pickle, gc, numpy as np, logging
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
import genv3, avito_price_pipeline_semantic as P
logging.disable(logging.WARNING)

def short_context(ms, i, a, b):
    """Сообщение с кандидатом и по две соседние реплики с каждой стороны (чтобы не раздувать память)."""
    out=[]
    for j in range(max(0,i-2), min(len(ms),i+3)):
        t=ms[j]['text']; role='SELLER' if ms[j]['side'] else 'BUYER'
        if j==i: t=t[max(0,a-160):a]+' [C] '+t[a:b]+' [/C] '+t[b:b+160]
        else: t=t[-120:] if j<i else t[:120]
        out.append(f'[{role}{j-i:+d}] {t}')
    return ' '.join(out)

def load(n): return pickle.load(open(f'c_{n}.pkl','rb'))
hv_c=HashingVectorizer(analyzer='char',ngram_range=(2,5),n_features=2**18,alternate_sign=False,norm=None,dtype=np.float32)
hv_w=HashingVectorizer(analyzer='word',token_pattern=r'(?u)\b\w+\b',ngram_range=(1,3),n_features=2**18,alternate_sign=False,norm=None,dtype=np.float32)

def matrices(n):
    d=load(n)
    X=hstack([hv_c.transform(d['text']), hv_w.transform(d['text'])],format='csr',dtype=np.float32)
    pickle.dump(X,open(f'X_{n}.pkl','wb'),protocol=4)

def fit_pred(Xtr, ftr, ytr, Xte, fte):
    tf=TfidfTransformer(sublinear_tf=True); dv=DictVectorizer(dtype=np.float32)
    from sklearn.preprocessing import MaxAbsScaler
    sc=MaxAbsScaler()
    A=hstack([sc.fit_transform(dv.fit_transform(ftr)), tf.fit_transform(Xtr)],format='csr',dtype=np.float32)
    B=hstack([sc.transform(dv.transform(fte)), tf.transform(Xte)],format='csr',dtype=np.float32)
    del Xtr,Xte; gc.collect()
    t=time.time()
    m=LogisticRegression(C=2.0,class_weight='balanced',solver='liblinear',tol=2e-2,max_iter=60,random_state=42).fit(A,ytr)
    print('solve',time.time()-t,m.n_iter_,flush=True)
    return m.decision_function(B).astype(np.float32)

if __name__=='__main__':
    t=time.time(); step=sys.argv[1]
    if step.startswith('cache'):
        n=step[5:]
        df=P.detect_and_read_csv(P.Path(n+'.csv'),require_target=n!='test')
        c,msgs=P.extract_candidates(df)
        for x in c: x.context=''
        text=[f'{x.vertical} {"SELLER" if x.side else "BUYER"} [{x.text}] '+short_context(msgs[x.row_idx],x.msg_idx,x.start,x.end) for x in c]
        y=P.labels_for_candidates(df,c) if n!='test' else None
        d={'df':df,'c':c,'y':y,'text':text,'msgs':msgs}
        if n=='train': d['folds']=P.choose_group_folds(c,y,5,42)
        pickle.dump(d,open(f'c_{n}.pkl','wb'),protocol=4)
    elif step.startswith('X'):
        matrices(step[1:])
    else:
        d=load('train'); y=d['y']; feats=[c.feature for c in d['c']]; folds=d.get('folds'); del d; gc.collect()
        X=pickle.load(open('X_train.pkl','rb'))
        if step.startswith('f'):
            a,b=folds[int(step[1])]
            Xa,Xb=X[a],X[b]; del X; gc.collect()
            p=fit_pred(Xa,[feats[i] for i in a],y[a],Xb,[feats[i] for i in b])
        else:
            v=load('val'); fv=[c.feature for c in v['c']]; Xv=pickle.load(open('X_val.pkl','rb'))
            if step=='testtr':
                del Xv; gc.collect(); t_=load('test'); p=fit_pred(X,feats,y,pickle.load(open('X_test.pkl','rb')),[c.feature for c in t_['c']])
            elif step=='val':
                p=fit_pred(X,feats,y,Xv,fv)
            else:
                from scipy.sparse import vstack
                t_=load('test'); Xa=vstack([X,Xv],format='csr'); ya=np.concatenate([y,v['y']]); del X,Xv; gc.collect()
                p=fit_pred(Xa,feats+fv,ya,pickle.load(open('X_test.pkl','rb')),[c.feature for c in t_['c']])
        np.save(f'p_{step}.npy',p)
    print(step,time.time()-t,flush=True)
