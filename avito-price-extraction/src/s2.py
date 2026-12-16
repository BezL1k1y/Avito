import pickle, numpy as np, re, collections, sys, gc
import lightgbm as lgb
import genv3, avito_price_pipeline_semantic as P

def load(n): 
    d=pickle.load(open(f'c_{n}.pkl','rb')); d.pop('text'); return d

def feats(d, s1):
    c=d['c']; msgs=d['msgs']; by=collections.defaultdict(list)
    for i,x in enumerate(c): by[x.row_idx].append(i)
    keys=sorted(k for k,v in c[0].feature.items() if not isinstance(v,str))
    X=[None]*len(c)
    for r,idx in by.items():
        ms=msgs[r]
        sc=np.array([s1[i] for i in idx]); order=np.argsort(-sc).argsort()
        val=[c[i].value or 0 for i in idx]
        buy=[v for i,v in zip(idx,val) if not c[i].side]; sel=[v for i,v in zip(idx,val) if c[i].side]
        mb=max(buy,default=0); ms_=max(sel,default=0); ma=max(val)
        lastb=max((c[i].msg_idx for i in idx if not c[i].side and (c[i].value or 0)>=10),default=-1)
        for k,i in enumerate(idx):
            x=c[i]; v=val[k]; t=x.text; m=ms[x.msg_idx]['text']
            same=[s1[j] for j in idx if c[j].text==t]
            over=[s1[j] for j in idx if j!=i and c[j].msg_idx==x.msg_idx and c[j].start<x.end and x.start<c[j].end]
            rest=[s1[j] for j in idx if c[j].text!=t]
            row=[x.feature[q] for q in keys]
            row+=[s1[i], order[k], s1[i]-sc.max(), s1[i]-max(rest,default=-20), len(same), max(same),
                  max(over,default=-20), s1[i]-max(over,default=-20), len(over),
                  int(not x.side and v==mb), int(not x.side and x.msg_idx==lastb),
                  v/(mb+1e-9), v/(ms_+1e-9), v/(ma+1e-9), len(buy), len(sel), int(v in sel), int(v<10),
                  x.start, len(m)-x.end, len(m), int(t.endswith('.')), int(t[-1:].isdigit()), int(m.strip()==t),
                  int(m[x.end:x.end+2].strip().startswith('?')),
                  P.VERTICALS.index(x.vertical)]
            X[i]=row
    return np.array(X,dtype=np.float32)

def best(d,p):
    n=len(d['df']); txt=['NONE']*n; pr=np.zeros(n)
    for x,q in zip(d['c'],p):
        if q>pr[x.row_idx]: pr[x.row_idx]=q; txt[x.row_idx]=x.text
    return txt,pr
def decide(d,txt,pr,th):
    return [t if q>=th[v] else 'NONE' for t,q,v in zip(txt,pr,d['df'].vertical)]
def thresholds(d,p):
    txt,pr=best(d,p); y=d['df'].target.to_numpy(); v=d['df'].vertical.to_numpy(); th={}
    for name in P.VERTICALS:
        m=v==name; T=(y[m]!='NONE').sum()
        o=np.argsort(-pr[m]); has=(np.array(txt,dtype=object)[m]!='NONE')[o]; hit=(np.array(txt,dtype=object)[m]==y[m])[o] & has
        f=2*np.cumsum(hit)/(np.cumsum(has)+T); k=int(np.argmax(f)); th[name]=float(pr[m][o][k])
    return th

tr=load('train'); va=load('val'); y=tr['y']
oof=np.zeros(len(y))
for i,(a,b) in enumerate(tr['folds']): oof[b]=np.load(f'p_f{i}.npy')
sv=np.load('p_val.npy')
A=np.nan_to_num(feats(tr,oof),posinf=1e30) ; 
V=np.nan_to_num(feats(va,sv),posinf=1e30); print(A.shape,V.shape)
params=dict(objective='binary',learning_rate=0.03,num_leaves=63,min_data_in_leaf=40,feature_fraction=0.8,
            bagging_fraction=0.8,bagging_freq=1,lambda_l2=2.0,verbosity=-1,seed=42,num_threads=1)
o2=np.zeros(len(y)); pv=np.zeros(len(va['c']))
te=load('test'); Te=np.nan_to_num(feats(te,np.load('p_testtr.npy')),posinf=1e30); pt=np.zeros(len(te['c']))
for a,b in tr['folds']:
    m=lgb.train(params,lgb.Dataset(A[a],y[a]),1200)
    o2[b]=m.predict(A[b]); pv+=m.predict(V)/5; pt+=m.predict(Te)/5
np.save('o2.npy',o2); np.save('pv.npy',pv)

res={}
for label,po,pvv in [('stage1',1/(1+np.exp(-oof)),1/(1+np.exp(-sv))),('stage2',o2,pv)]:
    th=thresholds(tr,po)
    for n,d,p in [('oof',tr,po),('val',va,pvv)]:
        pred=decide(d,*best(d,p),th); r=P.evaluate_predictions(d['df'],pred); res[label,n]=pred
        print(label,n,round(r['macro_f1'],4),{k:round(v['f1'],4) for k,v in r['verticals'].items()},P.paired_bootstrap_macro(d['df'],pred))
    pickle.dump(th,open(f'th_{label}.pkl','wb'))
# парный бутстрэп на val: вторая ступень минус первая
rng=np.random.default_rng(0); yt=va['df'].target.to_numpy(); vv=va['df'].vertical.to_numpy()
a=np.array(res['stage1','val'],dtype=object); b=np.array(res['stage2','val'],dtype=object); diff=[]
for _ in range(1000):
    fa=[];fb=[]
    for name in P.VERTICALS:
        s=rng.choice(np.flatnonzero(vv==name),(vv==name).sum())
        fa.append(P.exact_metric(yt[s],a[s])['f1']); fb.append(P.exact_metric(yt[s],b[s])['f1'])
    diff.append(np.mean(fb)-np.mean(fa))
print('stage2-stage1 val', np.quantile(diff,[.025,.5,.975]))

import pandas as pd
th=pickle.load(open('th_stage2.pkl','rb')); pred=decide(te,*best(te,pt),th)
df=te['df']
for t,ms in zip(pred,te['msgs']):
    assert t=='NONE' or any(t in m['text'] for m in ms)
out=pd.DataFrame({'chat_id':df.chat_id,'target_price':pred}); out.to_csv('answer.csv',index=False,encoding='utf-8')
chk=pd.read_csv('answer.csv',dtype=str,keep_default_na=False)
raw=pd.read_csv('test.csv',dtype=str,keep_default_na=False)
print('rows',len(chk),len(raw),'ids ok',set(chk.chat_id)==set(raw.chat_id),chk.chat_id.is_unique,'empty',(chk.target_price=='').sum(),list(chk.columns))
for n,d,p in [('val',va,decide(va,*best(va,pv),th)),('test',te,pred)]:
    print(n,{v:round(float(np.mean([x!='NONE' for x,w in zip(p,d['df'].vertical) if w==v])),3) for v in P.VERTICALS})
print(out[out.target_price!='NONE'].head(12).to_string())
