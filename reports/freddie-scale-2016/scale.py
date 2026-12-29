from pathlib import Path
import argparse, importlib.util, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from credit_scenarios.adaptation import fit_adapter
from credit_scenarios.features import FeatureEncoder, person_month
from credit_scenarios.metrics import CensoringKM, _weights, aj_incidence, brier_score, evaluate
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.splits import asof

HERE=Path(__file__).resolve().parent
ROLL=HERE.parent/'freddie-rolling-2026-12-10'
OLD=HERE.parent/'freddie-forward-2016'
FROZEN=HERE/'frozen'
FREEZE='2016-05'
BASEYEARS=(2010,2011,2012,2013,2014)
YEARS=(2016,2017,2018)

def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def js(path,x): path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def frame(root,ys):
    return pd.concat([pd.read_csv(root/'local_cache'/f'canonical_{y}.csv.gz',parse_dates=['prediction_date']) for y in ys],ignore_index=True)
def asadapt(a):
    a=asof(a.loc[a.prediction_date.between('2015-01-01','2015-06-30')],FREEZE)
    assert a.prediction_date.dt.year.eq(2015).all()
    return a
def cap(a,w):
    x=a.copy()
    late=x.duration.gt(w)
    x.loc[late,'duration']=w; x.loc[late,'event']=0
    return x
def counts(a): return dict(n=len(a),default=int(a.event.eq(1).sum()),prepay=int(a.event.eq(2).sum()))
def order(f):
    return f.sort_values(['prediction_date','loan_id'])
def tensors(f,enc):
    x,y,_,_=person_month(f,enc)
    return torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(y,dtype=torch.long)

def streamed_mlp(train,val,epochs=30,patience=6):
    # Same MLP, objective and early-stopping rule for both sizes; chunked loss avoids memory spikes.
    torch.manual_seed(42); torch.set_num_threads(2)
    obj=MLPModel(seed=42)
    obj.encoder=FeatureEncoder().fit(train)
    x,y=tensors(train,obj.encoder); vx,vy=tensors(val,obj.encoder)
    input_width=x.shape[1]
    obj.network=nn.Sequential(nn.Linear(input_width,64),nn.ReLU(),
                             nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    opt=torch.optim.AdamW(obj.network.parameters(),lr=.003,weight_decay=.001)
    rng=torch.Generator().manual_seed(42); best=float('inf'); stale=0; state=None
    obj.training_loss=[]; val_log=[]
    for epoch in range(epochs):
        obj.network.train()
        for k in torch.randperm(len(x),generator=rng).split(8192):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(obj.network(x[k]),y[k]);loss.backward();opt.step()
        obj.network.eval()
        with torch.no_grad():
            def loss_batched(a,b):
                return sum(float(nn.functional.cross_entropy(obj.network(u),v,reduction='sum'))
                           for u,v in zip(a.split(32768),b.split(32768)))
            tl=loss_batched(x,y)/len(train); vl=loss_batched(vx,vy)/len(val)
        if not np.isfinite(tl+vl): raise ValueError('Non-finite training loss')
        obj.training_loss.append(tl);val_log.append(vl)
        if vl<best-1e-6:
            best=vl;state={k:v.detach().clone() for k,v in obj.network.state_dict().items()};stale=0
        else: stale+=1
        if epoch==0 or (epoch+1)%5==0: print('EPOCH',epoch+1,round(tl,6),round(vl,6),flush=True)
        if stale>=patience: break
    obj.network.load_state_dict(state);obj.network.eval();obj.max_month=int(train.duration.max())
    obj.validation_loss=val_log
    return obj

def fit():
    if FROZEN.exists(): raise ValueError('frozen folder exists; do not overwrite')
    small_all=order(asof(frame(ROLL,BASEYEARS),FREEZE))
    split=small_all.prediction_date.iloc[int(.8*len(small_all))]
    val=small_all.loc[small_all.prediction_date.ge(split)]
    small=small_all.loc[small_all.prediction_date.lt(split)].sample(n=26000,random_state=2058).sort_values('loan_id')
    full_all=order(asof(frame(HERE,BASEYEARS),FREEZE))
    large=full_all.loc[full_all.prediction_date.lt(split)].sort_values('loan_id')
    assert set(small.loan_id).issubset(large.loan_id) and set(large.loan_id).isdisjoint(val.loan_id)
    calib_small=asadapt(frame(ROLL,(2015,)))
    calib_large=asadapt(frame(HERE,(2015,)))
    assert set(calib_small.loan_id).issubset(calib_large.loan_id) and set(large.loan_id).isdisjoint(calib_large.loan_id)
    old=json.loads((OLD/'frozen/receipt.json').read_text())
    assert len(small)==old['training_n'] and len(calib_small)==old['adaptation_n'] and len(val)==old['validation_n']
    settings=json.loads((ROLL/'results/chosen_settings.json').read_text())
    FROZEN.mkdir(exist_ok=False)
    count_table={k:{str(w):counts(cap(v,w)) for w in (3,6,12)} for k,v in [('small',calib_small),('full',calib_large)]}
    receipt=dict(last_report=FREEZE,val_starts=str(split.date()),bases={'small':counts(small),'full':counts(large)},
                 validation=counts(val),adjustment=count_table,untouched_test_years_at_freeze=[2017,2018],
                 protocol_sha256=digest(HERE/'SCALE_PROTOCOL.md'),runner_sha256=digest(HERE/'scale.py'),
                 loader_sha256=digest(HERE/'cohort_loader.py'))
    print('COUNTS',json.dumps(receipt),flush=True)
    ad={}
    for name,tr in [('small',small),('full',large)]:
        print('FIT_START',name,len(tr),flush=True);start=time.monotonic()
        model=streamed_mlp(tr,val)
        path=FROZEN/f'{name}.pkl';model.save(path)
        a=val.iloc[:3];np.testing.assert_allclose(MLPModel.load(path).predict_hazards(a),model.predict_hazards(a))
        receipt['bases'][name].update(epochs=len(model.training_loss),best_val=min(model.validation_loss),seconds=int(time.monotonic()-start))
        print('FIT_END',name,receipt['bases'][name],flush=True)
        for key,sample in [('small',cap(calib_small,12)),('full',cap(calib_large,12))]:
            for method in ('fixed','adaptive'):
                p,s=settings[f'mlp_{method}']
                a=fit_adapter(model,sample,adaptive=method=='adaptive',regularization=p,strength=s)
                ad[f'{name}_{key}_{method}']=dict(delta=a.delta.tolist(),status=a.status,lambda_base=p,strength=s)
    js(FROZEN/'adapters.json',ad)
    receipt['artifact_hashes']={n:digest(FROZEN/n) for n in ('small.pkl','full.pkl','adapters.json')}
    js(FROZEN/'receipt.json',receipt)
    print('SCALE_MODELS_FROZEN',flush=True)

def get_loader():
    spec=importlib.util.spec_from_file_location('cohort_loader',HERE/'cohort_loader.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def g_hist(d,e,w):
    total=np.bincount(d,weights=w,minlength=37)
    c=np.bincount(d[e==0],weights=w[e==0],minlength=37)
    risk=np.cumsum(total[::-1])[::-1]-(total-c)
    factor=1-np.divide(c,risk,out=np.zeros_like(c),where=risk>0)
    return np.r_[1.,np.cumprod(factor[:-1])]

def brier_pairs(curves,truth,year):
    names=[('base_volume','full_base','small_base'),('adapt_volume','full_full_fixed','full_small_fixed'),
           ('adaptive_vs_fixed','full_full_adaptive','full_full_fixed')]
    d=truth.duration.to_numpy(int);e=truth.event.to_numpy(int);n=len(d)
    terms=[];labels=[]
    for c in (1,2):
        hit=((d<=36)&(e==c)).astype(float)
        for tag,test,ref in names:
            da=(hit-curves[test][:,35,c])**2-(hit-curves[ref][:,35,c])**2
            terms.append(da);labels.append((tag,c))
    mat=np.column_stack(terms)
    terminal=(d<=36)&(e>0);known=terminal|(d>=36);g_at=np.where(terminal,d,36)
    def score(w):
        g=g_hist(d,e,w)[g_at]
        valid=known&(w>0)
        if np.any(g[valid]<.05): return np.full(len(labels),np.nan)
        q=np.zeros(n);q[valid]=w[valid]/g[valid]
        return q@mat/n
    actual=score(np.ones(n))
    k=CensoringKM.fit(d,e)
    for (name,test,ref),c,i in [(n,c,j) for c in (1,2) for j,n in enumerate(names,start=(c-1)*3)]:
        a=brier_score(curves[test][:,35,c],d,e,36,c,k)
        b=brier_score(curves[ref][:,35,c],d,e,36,c,k)
        np.testing.assert_allclose(actual[i],a-b,atol=1e-12)
    rng=np.random.default_rng(907+year)
    bs=np.array([score(np.bincount(rng.integers(0,n,n),minlength=n)) for _ in range(300)])
    if not np.isfinite(bs).all(): raise ValueError('Unsupported bootstrap resamples')
    lo,hi=np.quantile(bs,[.025,.975],axis=0)
    return [dict(vintage=year,comparison=tag,cause=c,n=n,delta=actual[j],lo=lo[j],hi=hi[j])
            for j,(tag,c) in enumerate(labels)]

def verify():
    receipt=json.loads((FROZEN/'receipt.json').read_text())
    assert receipt['protocol_sha256']==digest(HERE/'SCALE_PROTOCOL.md')
    assert receipt['runner_sha256']==digest(HERE/'scale.py')
    assert receipt['loader_sha256']==digest(HERE/'cohort_loader.py')
    for n,h in receipt['artifact_hashes'].items(): assert digest(FROZEN/n)==h
    return receipt
def score_year(year,archive):
    verify()
    m=get_loader()
    m.CFG={**m.CFG,'target_vintage':year,'test_start':f'{year}-07-01',
           'test_end_exclusive':f'{year+1}-07-01','min_file_reporting_date':f'{year+4}-05-01'}
    truth,audit=m.load_test(archive)
    out=HERE/f'test_{year}'; out.mkdir(exist_ok=False)
    ads=json.loads((FROZEN/'adapters.json').read_text());curves={}
    for b in ('small','full'):
        h=MLPModel.load(FROZEN/f'{b}.pkl').predict_hazards(truth,36)
        curves[f'{b}_base']=hazards_to_curves(h)
        for a in ('small','full'):
            for method in ('fixed','adaptive'):
                key=f'{b}_{a}_{method}'
                curves[key]=hazards_to_curves(m.apply(h,ads[key]))
    rows=[]
    for method,arr in curves.items():
        assert np.allclose(arr.sum(axis=2),1,atol=1e-6)
        for q in evaluate(arr,truth).itertuples():
            rows.append(dict(vintage=year,model=method,horizon=q.horizon,cause=q.cause,n=len(truth),
                 brier=q.brier,auc=q.auc,status=q.status,mean_predicted=float(arr[:,q.horizon-1,q.cause].mean()),
                 observed=aj_incidence(truth.duration,truth.event,q.horizon,q.cause)))
    assert len(rows)==60 and all(r['status']=='ok' for r in rows)
    eff=brier_pairs(curves,truth,year)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(eff).to_csv(out/'comparisons.csv',index=False)
    js(out/'test_receipt.json',dict(audit=audit,frozen_digest=digest(FROZEN/'receipt.json')))
    print('SCORED',year,len(truth),json.dumps(eff),flush=True)

def selftest():
    e=np.array([0,1,2,0,1,2]); d=np.array([4,7,8,36,36,34])
    for w in [np.ones(6),np.array([2,0,1,3,1,2])]:
        ix=np.repeat(np.arange(6),w.astype(int))
        k=CensoringKM.fit(d[ix],e[ix])
        np.testing.assert_allclose(g_hist(d,e,w)[:37],k.g_ge(np.arange(37)))
    a=pd.DataFrame({'duration':[12,13,16],'event':[1,1,2]})
    assert cap(a,12).event.tolist()==[1,0,0]
    assert get_loader().__name__=='cohort_loader'
    print('SCALE_PROTOCOL_TESTS_OK',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['selftest','fit','score','verify'])
    p.add_argument('--year',type=int,choices=YEARS);p.add_argument('--archive',type=Path)
    a=p.parse_args()
    if a.action=='fit': fit()
    elif a.action=='verify': print('VERIFIED',verify()['artifact_hashes'],flush=True)
    elif a.action=='selftest': selftest()
    elif a.year and a.archive and a.archive.is_file(): score_year(a.year,a.archive)
    else: p.error('score requires --year and --archive')

if __name__=='__main__': main()
