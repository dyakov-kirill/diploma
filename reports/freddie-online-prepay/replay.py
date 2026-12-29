from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np
import pandas as pd
import torch
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.models.curves import hazards_to_curves
from online import tilt, fit_offset, population

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'freddie-refinance-spread'
RANK=HERE.parent/'freddie-rank-calibration'
H=6

def read_module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def time(f):
    return f.prediction_date.dt.to_period('M').array.asi8

def ordered_curves(f):
    torch.set_num_threads(2)
    receipt=json.loads((OLD/'frozen'/'receipt.json').read_text())
    assert receipt['val']['end']=='2024-06-01'
    sys.path.insert(0,str(OLD))
    matrices=[]
    for seed in [42,91,172]:
        name=f'base-{seed}.pkl';path=OLD/'frozen'/name
        assert sha(path)==receipt['fit'][name]['sha256']
        m=MLPModel.load(path)
        v=m.predict_hazards(f,H).astype(float)
        matrices.append(hazards_to_curves(v/v.sum(2,keepdims=True)))
    return np.mean(matrices,axis=0)

def main():
    rank=read_module(RANK/'rank_calibration.py')
    old,a=rank.load(2024,'2024-07-01','2026-01-01','2026-05',H)
    new,b=rank.load(2025,'2025-01-01','2026-01-01','2026-05',H)
    for audit in (a,b):
        assert set(audit['excluded_reasons'])<={'no_complete_observation','short_remaining_term'},audit
    f=pd.concat([old,new],ignore_index=True)
    assert f.loan_id.is_unique
    matrix=ordered_curves(f)
    entry=time(f);t=f.duration.to_numpy(int);e=f.event.to_numpy(int)
    target=new.reset_index(drop=True)
    start=len(old);months=time(target)
    raw=matrix[start:,-1,:]
    pred={'frozen':raw,'mature_only':raw.copy(),'partial_included':raw.copy()}
    monthly=[]
    for month in np.unique(months):
        name=str(pd.Period(ordinal=int(month),freq='M'))
        choose=np.flatnonzero(months==month)
        cur=matrix[start+choose]
        row=dict(month=name,n=len(choose),used_reports_through=str(pd.Period(ordinal=int(month)-2,freq='M')),
                 observed=rank.observed(target.iloc[choose],H,2),frozen=float(cur[:,-1,2].mean()))
        for method in ('mature_only','partial_included'):
            i,d,event=population(entry,t,e,month,mature=method=='mature_only')
            assert np.all(entry[i]+d-1<=month-2) and set(i).isdisjoint(start+choose)
            w=np.exp2(-(month-2-entry[i])/3)
            offset=fit_offset(matrix[i],d,event,w)
            p=tilt(cur,offset)[:,-1,:]
            pred[method][choose]=p
            row[method]=dict(offset=offset,n_history=len(i),n_prepay=int((event==2).sum()),predicted=float(p[:,2].mean()))
        monthly.append(row)
        print('MONTH',json.dumps(row),flush=True)
    for p in pred.values():
        np.testing.assert_array_equal(p[:,1],raw[:,1])
        np.testing.assert_allclose(p.sum(1),1)
    periods={}
    for name,i in [('all',np.ones(len(target),bool)),('h1',target.prediction_date.dt.month.le(6).to_numpy()),
                   ('h2',target.prediction_date.dt.month.gt(6).to_numpy())]:
        sub=target.loc[i]
        periods[name]=dict(n=len(sub),start=str(sub.prediction_date.min().date()),end=str(sub.prediction_date.max().date()),
                           metrics={k:rank.metrics(sub,p[i],H) for k,p in pred.items()},
                           comparisons={k:rank.intervals(sub,raw[i],p[i],H) for k,p in pred.items() if k!='frozen'})
    d=periods['all']['comparisons']['partial_included']
    ok=d['brier2']['hi']<0 and d['gap2']['delta']<0 and all(periods[k]['comparisons']['partial_included']['brier2']['delta']<=0 for k in ('h1','h2'))
    result=dict(audit_history_2024=a,audit_targets_2025=b,months=monthly,periods=periods,passes_diagnostic=bool(ok),
                sha256={k:sha(HERE/k) for k in ('PROTOCOL.md','online.py','replay.py')})
    (HERE/'result.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('REPLAY_OK',ok,json.dumps(periods),flush=True)

if __name__=='__main__':main()
