"""Reproduce the matched PMMS spread diagnostic: freeze, then score."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from credit_scenarios.features import FeatureEncoder, person_month
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.models.curves import hazards_to_curves
from spread import attach, read_rates, SpreadEncoder

ROOT=Path(__file__).resolve().parent
RANK=ROOT.parent/'freddie-rank-calibration'
SEEDS=(42,91,172)
H=6

def import_path(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def details(f):
    return dict(n=len(f),default=int(f.event.eq(1).sum()),prepay=int(f.event.eq(2).sum()),
                start=str(f.prediction_date.min().date()),end=str(f.prediction_date.max().date()))

def design(f,enc):
    x,y,*_=person_month(f,enc)
    return torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(y,dtype=torch.long)

def new_network(width,seed,spread=False):
    torch.manual_seed(seed)
    n=nn.Sequential(nn.Linear(width-int(spread),64),nn.ReLU(),
                    nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    if spread:
        first=nn.Linear(width,64)
        with torch.no_grad():
            k=width-4 # new feature is inserted just before three age basis columns
            first.weight[:,:k]=n[0].weight[:,:k]
            first.weight[:,k]=0
            first.weight[:,k+1:]=n[0].weight[:,k:]
            first.bias.copy_(n[0].bias)
        n[0]=first
    return n

def fit(train,val,seed,spread=False):
    torch.set_num_threads(2)
    m=MLPModel(seed=seed)
    m.encoder=(SpreadEncoder() if spread else FeatureEncoder()).fit(train)
    x,y=design(train,m.encoder);v,w=design(val,m.encoder)
    m.network=new_network(x.shape[1],seed,spread)
    opt=torch.optim.AdamW(m.network.parameters(),lr=.003,weight_decay=.001)
    rng=torch.Generator().manual_seed(seed)
    best=float('inf');stale=0;m.training_loss=[];m.validation_loss=[]
    def loss(A,B):
        return sum(float(nn.functional.cross_entropy(m.network(a),b,reduction='sum'))
                   for a,b in zip(A.split(32768),B.split(32768)))
    for _ in range(30):
        m.network.train()
        for i in torch.randperm(len(x),generator=rng).split(8192):
            opt.zero_grad()
            nn.functional.cross_entropy(m.network(x[i]),y[i]).backward()
            opt.step()
        m.network.eval()
        with torch.no_grad():
            tr=loss(x,y)/len(train);vl=loss(v,w)/len(val)
        assert np.isfinite(tr+vl)
        m.training_loss.append(tr);m.validation_loss.append(vl)
        if vl<best-1e-6:
            best=vl;state={k:v.detach().clone() for k,v in m.network.state_dict().items()};stale=0
        else: stale+=1
        if stale>=6: break
    m.network.load_state_dict(state);m.max_month=H
    return m

def forecast(model,f):
    p=model.predict_hazards(f,H).astype(float)
    p=hazards_to_curves(p/p.sum(axis=2,keepdims=True))[:,-1,:]
    np.testing.assert_allclose(p.sum(1),1,atol=1e-10)
    assert np.isfinite(p).all() and (p>=0).all()
    return p

def fingerprints():
    loader=ROOT.parent/'freddie-recalibration'/'calendar_loader.py'
    return {p.name:digest(p) for p in (ROOT/'PROTOCOL.md',ROOT/'experiment.py',ROOT/'spread.py',ROOT/'pmms.csv',loader,RANK/'rank_calibration.py')}

def freeze(rank):
    r=read_rates(ROOT/'pmms.csv')
    frames=[];audits={}
    for y in (2021,2022,2023,2024):
        # Entries can start after their archive's origination year.
        f,audits[y]=rank.load(y,'2022-01-01','2024-07-01','2024-11',H)
        f=f.loc[f.prediction_date.ge('2022-01-01')&f.prediction_date.lt('2024-07-01')]
        frames.append(f)
        print('HISTORY',y,details(f),flush=True)
    data=attach(pd.concat(frames,ignore_index=True).sort_values(['prediction_date','loan_id']),r)
    assert data.loan_id.is_unique and (data.prediction_date.dt.to_period('M')+data.duration-1).le(pd.Period('2024-11','M')).all()
    tr=data.loc[data.prediction_date.lt('2024-04-01')]
    va=data.loc[data.prediction_date.ge('2024-04-01')]
    assert min(len(tr),len(va))>1000
    d=ROOT/'frozen';d.mkdir()
    fit_log={}
    sample=va.iloc[:20]
    for s in SEEDS:
        for name,use in [('base',False),('spread',True)]:
            m=fit(tr,va,s,use)
            path=d/f'{name}-{s}.pkl';m.save(path)
            np.testing.assert_allclose(forecast(m,sample),forecast(MLPModel.load(path),sample))
            fit_log[path.name]=dict(epochs=len(m.training_loss),validation_loss=min(m.validation_loss),sha256=digest(path))
            print('FIT',name,s,fit_log[path.name],flush=True)
    dump(d/'receipt.json',dict(train=details(tr),val=details(va),audits=audits,fingerprints=fingerprints(),
                              fit=fit_log,test_2025_loaded_in_this_run=False))

def score(rank):
    d=ROOT/'frozen'
    receipt=json.loads((d/'receipt.json').read_text())
    assert receipt['fingerprints']==fingerprints() and receipt['test_2025_loaded_in_this_run'] is False
    for name,p in receipt['fit'].items(): assert digest(d/name)==p['sha256']
    r=read_rates(ROOT/'pmms.csv')
    f,audit=rank.load(2025,'2025-01-01','2026-01-01','2026-05',H)
    f=attach(f,r)
    preds={}
    per_model={}
    for method in ('base','spread'):
        matrices=[forecast(MLPModel.load(d/f'{method}-{s}.pkl'),f) for s in SEEDS]
        preds[method]=np.mean(matrices,axis=0)
        per_model[method]=[rank.metrics(f,p,H) for p in matrices]
    prior_receipt=json.loads((rank.OLD/'frozen'/'receipt.json').read_text())
    assert prior_receipt['new_sha256']==digest(rank.MODEL)
    preds['old_frozen']=rank.matrix(f,H)
    years={}
    for name,mask in [('2025',np.ones(len(f),bool)),('2025-H1',f.prediction_date.lt('2025-07-01').to_numpy()),
                      ('2025-H2',f.prediction_date.ge('2025-07-01').to_numpy())]:
        sub=f.loc[mask]
        pay=rank.intervals(sub,preds['base'][mask],preds['spread'][mask],H)
        years[name]=dict(**details(sub),metrics={k:rank.metrics(sub,p[mask],H) for k,p in preds.items()},comparison=pay)
        print('SCORED',name,len(sub),pay,flush=True)
    all_c=years['2025']['comparison']
    success=(all_c['brier2']['hi']<0 and all_c['gap2']['delta']<=0 and all_c['brier1']['delta']<=.00005 and
             all(years[p]['comparison']['brier2']['delta']<0 for p in ('2025-H1','2025-H2')))
    monthly=[]
    for month,g in f.groupby(f.prediction_date.dt.strftime('%Y-%m')):
        ix=f.prediction_date.dt.strftime('%Y-%m').eq(month).to_numpy()
        monthly.append(dict(month=month,n=len(g),market=float(g.market_rate.iloc[0]),
                            asof=str(g.pmms_date.iloc[0].date()),spread=float(g.refi_spread_pp.mean()),
                            observed=rank.observed(g,H,2),base=float(preds['base'][ix,2].mean()),
                            spread_prediction=float(preds['spread'][ix,2].mean())))
    results=dict(audit=audit,windows=years,monthly=monthly,per_seed_2025=per_model,meets_diagnostic=bool(success))
    dump(ROOT/'evaluation.json',results)
    print('EVALUATION_OK',bool(success),flush=True)

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('stage',choices=('freeze','score'));ns=arg.parse_args()
    rank=import_path('rank',RANK/'rank_calibration.py')
    (freeze if ns.stage=='freeze' else score)(rank)

if __name__=='__main__': main()
