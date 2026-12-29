from pathlib import Path
import argparse
import importlib.util
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from credit_scenarios.features import FeatureEncoder
from credit_scenarios.models.mlp import MLPModel
from products import ProductEncoder, WIDTH, enrich

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'freddie-refinance-spread'
RANK=HERE.parent/'freddie-rank-calibration'
FROZEN=HERE/'frozen'
SEEDS=(42,91,172)
H=6

def read_module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    out=importlib.util.module_from_spec(spec);spec.loader.exec_module(out);return out

sys.path.append(str(OLD))
prev=read_module(OLD/'experiment.py')
rank=read_module(RANK/'rank_calibration.py')
previous_network=prev.new_network
receipt=json.loads((OLD/'frozen'/'receipt.json').read_text())

def write(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def network(width,seed,spread=False):
    if not spread: return previous_network(width,seed)
    common=previous_network(width-WIDTH,seed)
    f=nn.Linear(width,64)
    k=width-WIDTH-3
    with torch.no_grad():
        f.weight[:,:k]=common[0].weight[:,:k]
        f.weight[:,k:k+WIDTH]=0
        f.weight[:,k+WIDTH:]=common[0].weight[:,k:]
        f.bias.copy_(common[0].bias)
    common[0]=f
    return common

def fingerprint():
    ls=[HERE/'PROTOCOL.md',HERE/'products.py',HERE/'study.py',OLD/'experiment.py',OLD/'frozen'/'receipt.json',
        RANK/'rank_calibration.py',HERE.parent/'freddie-recalibration'/'calendar_loader.py']
    return {str(p.relative_to(HERE.parent)):rank.sha(p) for p in ls}

def freeze():
    f=[]
    for v in (2021,2022,2023,2024):
        a,b=rank.load(v,'2022-01-01','2024-07-01','2024-11',H)
        assert b['archive_sha256']==receipt['audits'][str(v)]['archive_sha256']
        f.append(enrich(a,v,b['widths'][0]))
        print('READY',v,len(a),flush=True)
    frame=pd.concat(f,ignore_index=True).sort_values(['prediction_date','loan_id'])
    assert frame.loan_id.is_unique
    tr=frame.loc[frame.prediction_date.lt('2024-04-01')]
    va=frame.loc[frame.prediction_date.ge('2024-04-01')]
    assert prev.details(tr)==receipt['train'] and prev.details(va)==receipt['val']
    prev.SpreadEncoder=ProductEncoder;prev.new_network=network
    x,_=prev.design(va.iloc[:40],FeatureEncoder().fit(tr))
    y,_=prev.design(va.iloc[:40],ProductEncoder().fit(tr))
    assert y.shape[1]-x.shape[1]==WIDTH
    FROZEN.mkdir()
    fit_log={}
    for s in SEEDS:
        torch.testing.assert_close(network(x.shape[1],s)(x),network(y.shape[1],s,True)(y))
        m=prev.fit(tr,va,s,True)
        path=FROZEN/f'candidate-{s}.pkl';m.save(path)
        np.testing.assert_array_equal(prev.forecast(m,va.iloc[:40]),prev.forecast(MLPModel.load(path),va.iloc[:40]))
        fit_log[path.name]=dict(epochs=len(m.training_loss),validation_loss=min(m.validation_loss),sha256=rank.sha(path))
        print('FIT',s,fit_log[path.name],flush=True)
    write(FROZEN/'receipt.json',dict(train=prev.details(tr),val=prev.details(va),fit=fit_log,fingerprints=fingerprint()))

def score():
    torch.set_num_threads(2)
    frozen=json.loads((FROZEN/'receipt.json').read_text())
    assert frozen['fingerprints']==fingerprint()
    f,audit=rank.load(2025,'2025-01-01','2026-01-01','2026-05',H)
    gold=json.loads((OLD/'evaluation.json').read_text())
    assert audit['archive_sha256']==gold['audit']['archive_sha256'] and len(f)==gold['windows']['2025']['n']
    f=enrich(f,2025,audit['widths'][0])
    pred={}
    for key in ('base','candidate'):
        probs=[]
        for s in SEEDS:
            name=f'{key}-{s}.pkl'
            path=(OLD/'frozen' if key=='base' else FROZEN)/name
            which=receipt if key=='base' else frozen
            assert rank.sha(path)==which['fit'][name]['sha256']
            probs.append(prev.forecast(MLPModel.load(path),f))
        pred[key]=np.mean(probs,axis=0)
    baseline=rank.metrics(f,pred['base'],H)
    for c in ('1','2'):
        for k in ('observed','predicted','brier','auc'):
            np.testing.assert_allclose(baseline[c][k],gold['windows']['2025']['metrics']['base'][c][k],atol=1e-12)
    windows={}
    for label,idx in [('all',np.ones(len(f),bool)),('h1',f.prediction_date.dt.month.le(6).to_numpy()),
                      ('h2',f.prediction_date.dt.month.gt(6).to_numpy())]:
        sub=f.loc[idx]
        windows[label]=dict(**prev.details(sub), metrics={k:rank.metrics(sub,p[idx],H) for k,p in pred.items()},
                            comparison=rank.intervals(sub,pred['base'][idx],pred['candidate'][idx],H))
    groups=[]
    for g,v in f.groupby('purpose'):
        i=f.purpose.eq(g).to_numpy()
        groups.append(dict(group=g,n=len(v),observed=rank.observed(v,H,2),
                           base=float(pred['base'][i,2].mean()),candidate=float(pred['candidate'][i,2].mean())))
    a=windows['all']['comparison']
    yes=(a['brier2']['hi']<0 and a['gap2']['delta']<=0 and a['brier1']['delta']<=.00005 and
         all(windows[k]['comparison']['brier2']['delta']<=0 for k in ('h1','h2')))
    write(HERE/'result.json',dict(windows=windows,groups=groups,passes=bool(yes),audit=audit,receipt=frozen,
                                  missing={c:int(f[c].isna().sum()) for c in ('dti','term')}))
    print('RESULT',json.dumps(dict(windows=windows,groups=groups,passes=bool(yes))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('freeze','score'));ns=p.parse_args()
    (freeze if ns.stage=='freeze' else score)()
