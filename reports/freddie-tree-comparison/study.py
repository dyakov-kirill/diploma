import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from credit_scenarios.features import FeatureEncoder, person_month, prediction_design
from credit_scenarios.models.mlp import MLPModel
from alternatives import endpoint, pick

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'freddie-refinance-spread'
RANK=ROOT.parent/'freddie-rank-calibration'
FROZEN=ROOT/'frozen'
H=6
SEEDS=(42,91,172)

def load(path):
    s=importlib.util.spec_from_file_location(path.stem,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
sys.path.append(str(OLD))
rank=load(RANK/'rank_calibration.py')
prev=load(OLD/'experiment.py')
old=json.loads((OLD/'frozen'/'receipt.json').read_text())
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def signs():
    paths=[ROOT/'PROTOCOL.md',ROOT/'alternatives.py',ROOT/'study.py',OLD/'experiment.py',OLD/'frozen'/'receipt.json',
           RANK/'rank_calibration.py',ROOT.parent/'freddie-recalibration'/'calendar_loader.py']
    return {str(p.relative_to(ROOT.parent)):rank.sha(p) for p in paths}

def boosted(leaves,steps=120):
    return HistGradientBoostingClassifier(max_iter=steps,learning_rate=.06,max_leaf_nodes=leaves,max_depth=4,
                                         min_samples_leaf=250,l2_regularization=3.,early_stopping=False,random_state=42)
def logit(C):return LogisticRegression(C=C,max_iter=400,solver='lbfgs',tol=1e-7)

def freeze():
    data=[]
    for y in (2021,2022,2023,2024):
        f,a=rank.load(y,'2022-01-01','2024-07-01','2024-11',H)
        assert old['audits'][str(y)]['archive_sha256']==a['archive_sha256']
        data.append(f);print('READY',y,len(f),flush=True)
    f=pd.concat(data,ignore_index=True).sort_values(['prediction_date','loan_id'])
    tr=f.loc[f.prediction_date.lt('2024-04-01')]
    va=f.loc[f.prediction_date.ge('2024-04-01')]
    assert prev.details(tr)==old['train'] and prev.details(va)==old['val']
    path=OLD/'frozen'/'base-42.pkl';assert rank.sha(path)==old['fit'][path.name]['sha256']
    enc=FeatureEncoder().fit(tr)
    np.testing.assert_array_equal(enc.transform(va),MLPModel.load(path).encoder.transform(va))
    x,y,*_=person_month(tr,enc);v,w,*_=person_month(va,enc)
    log_h=[];log_l=[];fitted={}
    for L in (7,15):
        m=boosted(L).fit(x,y)
        assert list(m.classes_)==[0,1,2]
        for i,p in enumerate(m.staged_predict_proba(v),1):
            if i in (40,80,120):
                value=log_loss(w,p,labels=[0,1,2]);log_h.append((float(value),(L,i)))
                print('VALIDATION BOOST',L,i,value,flush=True)
    L,i=pick(log_h)
    fitted['boost']=boosted(L,i).fit(x,y)
    np.testing.assert_allclose(log_loss(w,fitted['boost'].predict_proba(v)),min(t[0] for t in log_h),atol=1e-12)
    fits={}
    for C in (.03,.3,3.):
        m=logit(C).fit(x,y);value=log_loss(w,m.predict_proba(v),labels=[0,1,2])
        assert m.n_iter_.max()<m.max_iter
        fits[C]=m;log_l.append((float(value),C));print('VALIDATION LOGIT',C,value,flush=True)
    fitted['logit']=fits[pick(log_l)]
    for m in fitted.values():assert list(m.classes_)==[0,1,2]
    FROZEN.mkdir();saved={}
    for name,m in fitted.items():
        p=FROZEN/f'{name}.pkl'
        p.write_bytes(pickle.dumps((enc,m)))
        saved[name]=rank.sha(p)
    dump(FROZEN/'receipt.json',dict(fingerprint=signs(),fit=saved,boost_validation=log_h,logit_validation=log_l,
                                    boost_chosen=[L,i],logit_chosen=pick(log_l),train=prev.details(tr),val=prev.details(va)))

def score():
    freeze=json.loads((FROZEN/'receipt.json').read_text())
    assert freeze['fingerprint']==signs()
    f,audit=rank.load(2025,'2025-01-01','2026-01-01','2026-05',H)
    gold=json.loads((OLD/'evaluation.json').read_text())
    assert audit['archive_sha256']==gold['audit']['archive_sha256'] and len(f)==gold['windows']['2025']['n']
    preds={}
    matrix=[]
    for seed in SEEDS:
        p=OLD/'frozen'/f'base-{seed}.pkl'
        assert rank.sha(p)==old['fit'][p.name]['sha256']
        matrix.append(prev.forecast(MLPModel.load(p),f))
    preds['mlp']=np.mean(matrix,axis=0)
    for name,h in freeze['fit'].items():
        p=FROZEN/f'{name}.pkl';assert rank.sha(p)==h
        enc,m=pickle.loads(p.read_bytes())
        preds[name]=endpoint(m.predict_proba(prediction_design(f,enc,H)),H)
    m=rank.metrics(f,preds['mlp'],H)
    for c in ('1','2'):
        for k in ('observed','predicted','brier','auc'):
            np.testing.assert_allclose(m[c][k],gold['windows']['2025']['metrics']['base'][c][k],atol=1e-12)
    res={}
    for label,idx in [('all',np.ones(len(f),bool)),('h1',f.prediction_date.dt.month.le(6).to_numpy()),
                      ('h2',f.prediction_date.dt.month.gt(6).to_numpy())]:
        sub=f.loc[idx]
        res[label]=dict(**prev.details(sub), metrics={k:rank.metrics(sub,p[idx],H) for k,p in preds.items()},
                        compare={k:rank.intervals(sub,preds['mlp'][idx],p[idx],H) for k,p in preds.items() if k!='mlp'})
    passes={}
    for k in ('boost','logit'):
        a=res['all']['compare'][k]
        passes[k]=bool(a['brier2']['hi']<0 and a['gap2']['delta']<=0 and a['brier1']['delta']<=.00005 and
                       all(res[w]['compare'][k]['brier2']['delta']<=0 for w in ('h1','h2')))
    dump(ROOT/'result.json',dict(windows=res,passes=passes,configuration=freeze,audit=audit))
    for label,a in res.items():print('RESULT',label,json.dumps(a),flush=True)
    print('DIAGNOSTIC_RULE',passes,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('freeze','score'));ns=p.parse_args()
    import torch
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        (freeze if ns.stage=='freeze' else score)()
