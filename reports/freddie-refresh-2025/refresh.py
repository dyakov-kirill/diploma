from pathlib import Path
import argparse, importlib.util, hashlib, json
import numpy as np
import pandas as pd
from credit_scenarios.metrics import aj_incidence, paired_brier_interval
from credit_scenarios.models.mlp import MLPModel

HERE=Path(__file__).resolve().parent
SCALE=HERE.parent/'freddie-scale-2016'
SHORT=HERE.parent/'freddie-short-calibration'
CAL=HERE.parent/'freddie-recalibration'
H=12
def imp(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x);return x
short=imp('short_model',SHORT/'short.py')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,v):path.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def aj_probs(f):
    d=f.duration;e=f.event
    a,b=[float(aj_incidence(d,e,H,c)) for c in (1,2)]
    assert np.isfinite([a,b]).all() and a+b<=1
    return [1-a-b,a,b]
def details(f):
    return dict(n=len(f),default=int(f.event.eq(1).sum()),prepay=int(f.event.eq(2).sum()),
                start=str(f.prediction_date.min().date()),end=str(f.prediction_date.max().date()))

def freeze():
    f=pd.concat([pd.read_csv(HERE/f'loans_{y}.csv.gz',parse_dates=['prediction_date']) for y in (2021,2022,2023)],ignore_index=True)
    assert f.loan_id.is_unique
    assert (f.prediction_date.dt.to_period('M')+f.duration-1).le(pd.Period('2024-11','M')).all()
    tr=f.loc[f.prediction_date.lt('2023-04-01')].sort_values(['prediction_date','loan_id'])
    va=f.loc[f.prediction_date.ge('2023-04-01')&f.prediction_date.lt('2023-07-01')]
    hist=f.loc[f.prediction_date.ge('2023-07-01')]
    assert min(len(tr),len(va),len(hist))>1000
    assert set(tr.loan_id).isdisjoint(va.loan_id) and set(hist.loan_id).isdisjoint(tr.loan_id) and set(hist.loan_id).isdisjoint(va.loan_id)
    d=HERE/'frozen';d.mkdir(exist_ok=False)
    trainer=imp('scale',SCALE/'scale.py')
    print('REFRESH_FITTING',details(tr),details(va),details(hist),flush=True)
    model=trainer.streamed_mlp(tr,va);model.save(d/'refreshed.pkl')
    np.testing.assert_allclose(short.get_probs(MLPModel.load(d/'refreshed.pkl'),va.iloc[:5]),short.get_probs(model,va.iloc[:5]))
    old=short.verify(2024)
    receipt=dict(test_vintage=2025,latest_input_report='2024-11',train=details(tr),validation=details(va),historical=details(hist),
                 benchmark_probs=aj_probs(hist),older_adjustment=old['applied_offset'],new_epochs=len(model.training_loss),
                 new_sha256=sha(d/'refreshed.pkl'),old_sha256=sha(short.cal.BASE),protocol_sha256=sha(HERE/'REFRESH_PROTOCOL.md'),
                 runner_sha256=sha(HERE/'refresh.py'),loader_sha256=sha(CAL/'calendar_loader.py'),legacy_adjuster_sha256=sha(SHORT/'short.py'),
                 datasets={str(y):sha(HERE/f'audit_{y}.json') for y in (2021,2022,2023)},test_archive_read_before_freeze=False)
    save(d/'receipt.json',receipt)
    print('REFRESH_FROZEN',json.dumps(receipt),flush=True)
def verify():
    d=HERE/'frozen';r=json.loads((d/'receipt.json').read_text())
    for key,p in [('new_sha256',d/'refreshed.pkl'),('old_sha256',short.cal.BASE),('protocol_sha256',HERE/'REFRESH_PROTOCOL.md'),
                  ('runner_sha256',HERE/'refresh.py'),('loader_sha256',CAL/'calendar_loader.py'),('legacy_adjuster_sha256',SHORT/'short.py')]:
        assert r[key]==sha(p)
    assert r['test_archive_read_before_freeze'] is False
    return r
def score(path):
    rec=verify()
    loader=imp('calendar_loader',CAL/'calendar_loader.py')
    loader.CFG=dict(loader.CFG,target_vintage=2025,test_start='2025-01-01',test_end_exclusive='2025-07-01',
           min_file_reporting_date='2026-05-01',raw_cap='202605',max_followup=12)
    f,audit=loader.load_test(path)
    assert f.prediction_date.ge('2025-01-01').all() and f.prediction_date.lt('2025-07-01').all()
    assert (f.prediction_date.dt.to_period('M')+f.duration-1).le(pd.Period('2026-05','M')).all()
    old=short.get_probs(short.cal.base(),f)
    adj=short.adjust(old,rec['older_adjustment'])
    new=short.get_probs(MLPModel.load(HERE/'frozen/refreshed.pkl'),f)
    hist=np.repeat(np.asarray(rec['benchmark_probs'])[None,:],len(f),axis=0)
    preds={'old':old,'old_corrected':adj,'refreshed':new,'recent_frequency':hist}
    scores={name:short.get_metrics(f,x) for name,x in preds.items()}
    for value in preds.values():np.testing.assert_allclose(value.sum(axis=1),1)
    effect=short.resample(f,adj,new,2025)
    vs_simple=short.resample(f,hist,new,2025)
    a=scores['old_corrected']['2']['brier'];b=scores['refreshed']['2']['brier']
    lo,hi=paired_brier_interval(new[:,2],adj[:,2],f,H,2,repeats=250,seed=958)
    gap=abs(scores['refreshed']['1']['observed']-scores['refreshed']['1']['predicted'])
    success=bool(effect['gap_hi']<0 and effect['delta_brier']<=0 and b-a<=.001)
    groups=[]
    # Shared ranking for direct calibration comparison; equal-size groups defined by refreshed raw score.
    ranks=pd.qcut(pd.Series(new[:,1]).rank(method='first'),5,labels=False).to_numpy()
    for i in range(5):
        sel=ranks==i
        o=aj_incidence(f.duration.to_numpy()[sel],f.event.to_numpy()[sel],H,1)
        for name,x in preds.items():
            groups.append(dict(group=i+1,n=int(sel.sum()),method=name,observed=o,predicted=float(x[sel,1].mean())))
    results=dict(audit=audit,scores=scores,default_vs_legacy=effect,default_vs_frequency=vs_simple,
                 prepay_vs_legacy=dict(delta=b-a,lo=lo,hi=hi),success=success,practical_gap_at_most_0_1pp=bool(gap<=.001))
    out=HERE/'results';out.mkdir(exist_ok=False)
    save(out/'evaluation.json',results)
    pd.DataFrame(groups).to_csv(out/'risk_groups.csv',index=False)
    pd.DataFrame([dict(model=n,cause=c,n=len(f),**x) for n,s in scores.items() for c,x in s.items()]).to_csv(out/'metrics.csv',index=False)
    print('REFRESH_EVAL_OK',json.dumps(results),flush=True)
def selftest():
    f=pd.DataFrame({'duration':[4,6,12,12],'event':[1,2,0,0]})
    np.testing.assert_allclose(aj_probs(f),[.5,.25,.25])
    d=pd.Timestamp('2025-06-01').to_period('M')
    assert d+11==pd.Period('2026-05','M')
    p=np.array([[.9,.05,.05]])
    np.testing.assert_allclose(short.adjust(p,1.2)[:,2],p[:,2])
    print('REFRESH_PROTOCOL_TESTS_OK',flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['selftest','freeze','score'])
    a.add_argument('--archive',type=Path)
    p=a.parse_args()
    if p.action=='selftest':selftest()
    elif p.action=='freeze':freeze()
    elif p.action=='score' and p.archive and p.archive.is_file():score(p.archive)
    else:a.error('score requires --archive')
if __name__=='__main__':main()
