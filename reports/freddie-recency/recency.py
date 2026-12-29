from pathlib import Path
import argparse, importlib.util, hashlib, json
import numpy as np
import pandas as pd
from credit_scenarios.metrics import aj_incidence, evaluate, paired_brier_interval
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.splits import asof

HERE=Path(__file__).resolve().parent
SCALE=HERE.parent/'freddie-scale-2016'
YEARS=(2017,2018,2019,2020)
def imp(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
    return x
def fd(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pool(year):
    paths=[SCALE/'local_cache'/f'canonical_{y}.csv.gz' for y in range(2010,2016)]
    paths.extend(HERE/f'training_{y}.csv.gz' for y in range(2016,min(2018,year-2)))
    x=pd.concat([pd.read_csv(p,parse_dates=['prediction_date']) for p in paths],ignore_index=True)
    assert x.loan_id.is_unique
    return x
def get_samples(x,start,last_report,train_n=2000,val_n=1000):
    dates=pd.period_range(f'{start}-07',periods=12,freq='M')
    indexed=x.prediction_date.dt.to_period('M')
    shortlist=asof(x.loc[indexed.isin(dates)],last_report)
    assert len(shortlist)>0
    assert dates[-1]+35<=pd.Period(last_report,freq='M')
    assert shortlist.duration.max()>=36
    groups=[]; summary={}
    for i,month in enumerate(dates):
        count=train_n if i<9 else val_n
        part=shortlist.loc[shortlist.prediction_date.dt.to_period('M').eq(month)].sort_values('loan_id')
        if len(part)<count: raise ValueError(f'{month} has only {len(part)}: quota {count}')
        groups.append(part.sample(count,random_state=504+i).sort_values('loan_id'))
        summary[str(month)]={'pool':len(part),'sample':count}
    a=pd.concat(groups[:9],ignore_index=True);b=pd.concat(groups[9:],ignore_index=True)
    assert len(a)==9*train_n and len(b)==3*val_n and set(a.loan_id).isdisjoint(b.loan_id)
    return a,b,summary
def calendar(year):
    return {'old':year-7,'recent':year-4}
def freeze(year):
    d=HERE/f'frozen_{year}'
    if (d/'receipt.json').exists():
        verify(year)
        print('REUSE_FROZEN',year,flush=True)
        return
    d.mkdir(exist_ok=False)
    s=imp('scale',SCALE/'scale.py')
    x=pool(year)
    out={}
    for method,year0 in calendar(year).items():
        tr,va,months=get_samples(x,year0,f'{year}-05')
        print('RECENCY_FIT',year,method,len(tr),len(va),str(tr.prediction_date.min().date()),str(va.prediction_date.max().date()),flush=True)
        model=s.streamed_mlp(tr,va)
        path=d/f'{method}.pkl';model.save(path)
        v=va.iloc[:5];np.testing.assert_allclose(MLPModel.load(path).predict_hazards(v),model.predict_hazards(v))
        out[method]=dict(train_n=len(tr),val_n=len(va),train_default=int(tr.event.eq(1).sum()),
            train_prepay=int(tr.event.eq(2).sum()),train_start=str(tr.prediction_date.min().date()),train_end=str(tr.prediction_date.max().date()),
            val_start=str(va.prediction_date.min().date()),val_end=str(va.prediction_date.max().date()),epochs=len(model.training_loss),
            month_quotas=months,model_sha256=fd(path))
    dump(d/'receipt.json',dict(year=year,report_cap=f'{year}-05',protocol_sha256=fd(HERE/'RECENCY_PROTOCOL.md'),
                            runner_sha256=fd(HERE/'recency.py'),trainer_sha256=fd(SCALE/'scale.py'),
                            loader_sha256=fd(SCALE/'cohort_loader.py'),models=out))
    print('RECENCY_FROZEN',year,flush=True)
def verify(year):
    d=HERE/f'frozen_{year}'
    v=json.loads((d/'receipt.json').read_text())
    assert v['protocol_sha256']==fd(HERE/'RECENCY_PROTOCOL.md') and v['runner_sha256']==fd(HERE/'recency.py')
    assert v['trainer_sha256']==fd(SCALE/'scale.py') and v['loader_sha256']==fd(SCALE/'cohort_loader.py')
    assert all(fd(d/f'{k}.pkl')==o['model_sha256'] for k,o in v['models'].items())
    return v
def score(year,file):
    rec=verify(year)
    addr=HERE/f'eval_{year}'
    if (addr/'analysis_receipt.json').is_file():
        print('SCORES_ALREADY_VERIFIED',year,flush=True)
        return
    m=imp('cohort_loader',SCALE/'cohort_loader.py')
    m.CFG={**m.CFG,'target_vintage':year,'test_start':f'{year}-07-01',
           'test_end_exclusive':f'{year+1}-07-01','min_file_reporting_date':f'{year+4}-05-01'}
    truth,archive=m.load_test(file)
    models={k:MLPModel.load(HERE/f'frozen_{year}'/f'{k}.pkl') for k in ('old','recent')}
    curves={name:hazards_to_curves(obj.predict_hazards(truth,36)) for name,obj in models.items()}
    for curve in curves.values():
        np.testing.assert_allclose(curve.sum(axis=2),1,atol=1e-6)
    rows=[]
    for name,p in curves.items():
        for q in evaluate(p,truth,horizons=(12,24,36)).itertuples():
            rows.append(dict(vintage=year,model=name,n=len(truth),horizon=q.horizon,cause=q.cause,brier=q.brier,auc=q.auc,
              status=q.status,predicted=float(p[:,q.horizon-1,q.cause].mean()),observed=aj_incidence(truth.duration,truth.event,q.horizon,q.cause)))
    p=pd.DataFrame(rows)
    assert len(p)==12 and p.brier.notna().all() and p.status.eq('ok').all()
    comp=[]
    for c in (1,2):
        a,b=curves['recent'][:,35,c],curves['old'][:,35,c]
        lo,hi=paired_brier_interval(a,b,truth,36,c,repeats=250,seed=911+year+c)
        q=p.loc[p.cause.eq(c)&p.horizon.eq(36)].set_index('model')
        delta=q.loc['recent','brier']-q.loc['old','brier']
        assert np.isfinite([lo,hi,delta]).all()
        comp.append(dict(vintage=year,n=len(truth),cause=c,delta=delta,lo=lo,hi=hi))
    addr.mkdir(exist_ok=False)
    p.to_csv(addr/'metrics.csv',index=False)
    pd.DataFrame(comp).to_csv(addr/'comparison.csv',index=False)
    dump(addr/'analysis_receipt.json',{'archive':archive,'model_sha256':{k:v['model_sha256'] for k,v in rec['models'].items()},
                                      'metrics_sha256':fd(addr/'metrics.csv'),'comparison_sha256':fd(addr/'comparison.csv')})
    print('RECENCY_SCORE_OK',year,len(truth),comp,flush=True)
def selftest():
    months=pd.period_range('2013-07',periods=12,freq='M').to_timestamp()
    records=[]
    for i,m in enumerate(months):
        for j in range(4): records.append(dict(loan_id=f'{i}-{j}',prediction_date=m,duration=36,event=0))
    x=pd.DataFrame(records)
    t,v,counts=get_samples(x,2013,'2017-05',2,1)
    assert len(t)==18 and len(v)==3 and len(counts)==12
    assert t.groupby(t.prediction_date).size().eq(2).all() and v.groupby(v.prediction_date).size().eq(1).all()
    assert t.prediction_date.max()<v.prediction_date.min()
    try: get_samples(x,2013,'2017-04',2,1)
    except AssertionError: pass
    else: raise AssertionError('short window passed')
    assert calendar(2020)=={'old':2013,'recent':2016}
    print('RECENCY_PROTOCOL_TESTS_OK',flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['selftest','freeze','score'])
    a.add_argument('--year',type=int,choices=YEARS);a.add_argument('--archive',type=Path)
    p=a.parse_args()
    if p.action=='selftest': selftest()
    elif p.action=='freeze' and p.year: freeze(p.year)
    elif p.action=='score' and p.year and p.archive and p.archive.is_file(): score(p.year,p.archive)
    else: a.error('freeze/score requires --year; score also requires --archive')

if __name__=='__main__':main()
