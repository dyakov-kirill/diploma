from pathlib import Path
import argparse, importlib.util, hashlib, json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from credit_scenarios.metrics import CensoringKM,aj_incidence,brier_score,cumulative_auc
from credit_scenarios.models.curves import hazards_to_curves

HERE=Path(__file__).resolve().parent
CAL=HERE.parent/'freddie-recalibration'
YEARS=(2023,2024)
H=12
GRID=np.round(np.arange(13)/10,2)

def imp(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x);return x
cal=imp('previous_calibration',CAL/'calibrate.py')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def load(vintage,report_year,path):
    loader=imp('bounded_loader',CAL/'calendar_loader.py')
    loader.CFG=dict(loader.CFG,target_vintage=vintage,test_start=f'{vintage}-07-01',
                    test_end_exclusive=f'{vintage+1}-07-01',min_file_reporting_date=f'{report_year}-05-01',
                    raw_cap=f'{report_year}05',max_followup=H)
    f,audit=loader.load_test(path)
    assert (f.prediction_date.dt.to_period('M')+f.duration-1).le(pd.Period(f'{report_year}-05','M')).all()
    assert f.duration.max()==H and f.loan_id.is_unique
    return f,audit
def adjust(p,delta):
    p=np.asarray(p,dtype=float)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-10)
    if delta==0:return p.copy()
    # reallocates only between event-free and default; full prepayment is immutable.
    q=1-p[:,2]
    base=np.divide(p[:,1],q,out=np.zeros(len(q)),where=q>0)
    d=q*expit(logit(base)+delta)
    out=np.column_stack([q-d,d,p[:,2]])
    np.testing.assert_allclose(out.sum(1),1,atol=1e-12)
    assert np.array_equal(out[:,2],p[:,2]) and (out>=0).all()
    return out
def get_probs(model,f):
    return hazards_to_curves(cal.adjust(model.predict_hazards(f,H),[0,0]))[:,H-1,:]
def get_metrics(f,p):
    d=f.duration;e=f.event;k=CensoringKM.fit(d,e)
    return {str(c):dict(observed=float(aj_incidence(d,e,H,c)),predicted=float(p[:,c].mean()),
         brier=float(brier_score(p[:,c],d,e,H,c,k)),auc=float(cumulative_auc(p[:,c],d,e,H,c,k)),
         events=int((e.eq(c)&d.le(H)).sum())) for c in (1,2)}
def compare_old_new(old,new):
    a=old['1'];b=new['1']
    return abs(b['predicted']-b['observed'])<abs(a['predicted']-a['observed']) and b['brier']<=a['brier'] and new['2']['brier']==old['2']['brier']
def freeze(year):
    v=year-2
    f,audit=load(v,year,Path.home()/'Downloads'/f'sample_{v}.zip')
    # Split by a whole entry month with a target 25% later block.
    # This uses cohort sizes only, not event labels.
    dates=sorted(f.prediction_date.unique())
    feasible=[(abs(f.prediction_date.ge(d).mean()-.25),d) for d in dates
              if f.prediction_date.ge(d).sum()>1000 and f.prediction_date.lt(d).sum()>1000]
    if not feasible: raise ValueError('Too few eligible entries for separate fit and guard')
    split=pd.Timestamp(min(feasible)[1])
    fit=f.loc[f.prediction_date.lt(split)].copy()
    check=f.loc[f.prediction_date.ge(split)].copy()
    assert f.prediction_date.lt(pd.Timestamp(f'{v+1}-07-01')).all()
    assert len(fit)>1000 and len(check)>1000 and set(fit.loan_id).isdisjoint(check.loan_id)
    model=cal.base()
    p=get_probs(model,fit)
    o=aj_incidence(fit.duration,fit.event,H,1)
    candidate=min(GRID,key=lambda z:(abs(adjust(p,z)[:,1].mean()-o),z))
    x=get_probs(model,check)
    raw=get_metrics(check,x);new=get_metrics(check,adjust(x,candidate))
    applied=float(candidate if compare_old_new(raw,new) else 0)
    assert float(candidate)>=0 and applied>=0
    d=HERE/f'frozen_{year}';d.mkdir(exist_ok=False)
    receipt=dict(test_vintage=year,report_cap=f'{year}-05',calibration_vintage=v,
                 cal_n=len(fit),guard_n=len(check),guard_start=str(split.date()),candidate_offset=float(candidate),applied_offset=applied,
                 cal_observed=float(o),historical_guard_raw=raw,historical_guard_candidate=new,
                 model_sha256=sha(cal.BASE),protocol_sha256=sha(HERE/'SHORT_PROTOCOL.md'),
                 runner_sha256=sha(HERE/'short.py'),loader_sha256=sha(CAL/'calendar_loader.py'),
                 calibration_history=audit,test_data_read_before_freeze=0)
    dump(d/'receipt.json',receipt)
    print('SHORT_FROZEN',year,json.dumps(receipt),flush=True)

def resample(f,base,corrected,year):
    e=f.event.to_numpy(int);d=f.duration.to_numpy(int);n=len(d)
    case=(e==1)&(d<=H);terminal=(e>0)&(d<=H);known=terminal|(d>=H)
    t=np.where(terminal,d,H)
    rb=(case-corrected[:,1])**2-(case-base[:,1])**2
    def effects(w):
        o=cal.boot_aj(d,e,w,1)
        new=np.dot(w,corrected[:,1])/n;old=np.dot(w,base[:,1])/n
        g=cal.boot_g(d,e,w)[t]; keep=known&(w>0)
        if np.any(g[keep]<.05):raise ValueError('unsupported follow-up in bootstrap')
        q=np.zeros(n);q[keep]=w[keep]/g[keep]
        return abs(new-o)-abs(old-o),np.dot(q,rb)/n
    original=effects(np.ones(n))
    k=CensoringKM.fit(d,e)
    np.testing.assert_allclose(original[1],brier_score(corrected[:,1],d,e,H,1,k)-brier_score(base[:,1],d,e,H,1,k),atol=1e-12)
    gen=np.random.default_rng(550+year)
    runs=np.array([effects(np.bincount(gen.integers(0,n,n),minlength=n)) for _ in range(300)])
    lo,hi=np.quantile(runs,[.025,.975],axis=0)
    return dict(delta_gap=float(original[0]),gap_lo=float(lo[0]),gap_hi=float(hi[0]),delta_brier=float(original[1]),
                brier_lo=float(lo[1]),brier_hi=float(hi[1]))
def verify(year):
    a=json.loads((HERE/f'frozen_{year}'/'receipt.json').read_text())
    assert a['test_data_read_before_freeze']==0 and a['model_sha256']==sha(cal.BASE)
    for k,path in [('protocol_sha256',HERE/'SHORT_PROTOCOL.md'),('runner_sha256',HERE/'short.py'),('loader_sha256',CAL/'calendar_loader.py')]:
        assert a[k]==sha(path)
    return a
def score(year,file):
    r=verify(year)
    f,audit=load(year,year+2,file)
    assert (f.prediction_date.dt.to_period('M')+11).max()<=pd.Period(f'{year+2}-05','M')
    p=get_probs(cal.base(),f);v=adjust(p,r['applied_offset'])
    a=get_metrics(f,p);b=get_metrics(f,v)
    assert np.isfinite([a['1']['brier'],b['1']['brier'],a['2']['brier'],b['2']['brier']]).all()
    assert np.array_equal(p[:,2],v[:,2])
    effect=resample(f,p,v,year)
    np.testing.assert_allclose(effect['delta_gap'],abs(b['1']['predicted']-b['1']['observed'])-abs(a['1']['predicted']-a['1']['observed']),atol=1e-12)
    success=bool(effect['gap_hi']<0 and effect['delta_brier']<=0 and b['2']['brier']==a['2']['brier'])
    out=HERE/f'eval_{year}';out.mkdir(exist_ok=False)
    dump(out/'result.json',dict(year=year,n=len(f),raw=a,corrected=b,effect=effect,passed=success,
                               applied_offset=r['applied_offset'],audit=audit,receipt_sha256=sha(HERE/f'frozen_{year}'/'receipt.json')))
    bins=pd.qcut(pd.Series(p[:,1]).rank(method='first'),5,labels=False).to_numpy()
    rows=[]
    for i in range(5):
        cut=bins==i;o=aj_incidence(f.duration.to_numpy()[cut],f.event.to_numpy()[cut],H,1)
        rows.append(dict(year=year,group=i+1,n=int(cut.sum()),observed=o,raw=p[cut,1].mean(),corrected=v[cut,1].mean()))
    pd.DataFrame(rows).to_csv(out/'groups.csv',index=False)
    print('SHORT_EVAL_OK',year,len(f),a,b,effect,success,flush=True)

def selftest():
    p=np.array([[.80,.05,.15],[.92,.00,.08],[.02,.08,.90]])
    a=adjust(p,.4)
    assert np.array_equal(p[:,2],a[:,2]) and np.array_equal(adjust(p,0),p)
    assert (a[[0,2],1]>p[[0,2],1]).all() and a[1,1]==0
    r={'1':dict(predicted=.01,observed=.02,brier=.065),'2':dict(brier=.12)}
    assert compare_old_new(r,{'1':dict(predicted=.017,observed=.02,brier=.064),'2':dict(brier=.12)})
    assert not compare_old_new(r,{'1':dict(predicted=.017,observed=.02,brier=.066),'2':dict(brier=.12)})
    print('SHORT_CALIBRATION_TESTS_OK',flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['selftest','freeze','score'])
    a.add_argument('--year',type=int,choices=YEARS);a.add_argument('--archive',type=Path)
    p=a.parse_args()
    if p.action=='selftest':selftest()
    elif p.action=='freeze' and p.year:freeze(p.year)
    elif p.action=='score' and p.year and p.archive and p.archive.is_file():score(p.year,p.archive)
    else:a.error('freeze/score requires --year; score requires --archive')

if __name__=='__main__':main()
