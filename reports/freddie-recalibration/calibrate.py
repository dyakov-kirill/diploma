from pathlib import Path
import argparse, importlib.util, hashlib, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from credit_scenarios.metrics import aj_incidence,evaluate,brier_score,CensoringKM
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.models.mlp import MLPModel

HERE=Path(__file__).resolve().parent
SCALE=HERE.parent/'freddie-scale-2016'
BASE_DIR=HERE.parent/'freddie-recency'/'frozen_2020'
BASE=BASE_DIR/'recent.pkl'
YEARS=(2021,2022)
HORIZONS=(12,24,36)
WEIGHTS={12:3.,24:2.,36:1.}
TOL=.001
LAMBDA=.10

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,v):path.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def base():
    receipt=json.loads((BASE_DIR/'receipt.json').read_text())
    assert receipt['models']['recent']['model_sha256']==sha(BASE)
    return MLPModel.load(BASE)
def adjust(h,delta):
    x=np.asarray(h,dtype=np.float64)
    assert np.isfinite(x).all() and (x>=0).all() and np.max(np.abs(x.sum(axis=2)-1))<2e-6
    x=x*np.exp([0,*delta])
    return x/x.sum(axis=2,keepdims=True)
def mean_cif(h,delta):
    x=adjust(h,delta)
    s=np.cumprod(x[:,:,0],axis=1)
    prev=np.concatenate((np.ones((len(s),1)),s[:,:-1]),axis=1)
    return np.mean(np.sum(prev[:,:,None]*x[:,:,1:],axis=1),axis=0)
def observed(f,h):
    return np.array([aj_incidence(f.duration,f.event,h,k) for k in (1,2)])
def anchor(year,h):
    f=pd.read_csv(HERE/f'calibration_{year}_{h}.csv.gz',parse_dates=['prediction_date'])
    cap=pd.Period(f'{year}-05',freq='M')
    assert (f.prediction_date.dt.to_period('M')+f.duration-1).le(cap).all() and f.duration.max()==h
    assert f.loan_id.is_unique
    return f
def gp(p): return logit(np.clip(p,1e-5,1-1e-5))
def estimate(anchors,penalty=LAMBDA):
    def objective(d):
        errors=[WEIGHTS[t]*np.sum((gp(mean_cif(h,d))-gp(obs))**2) for t,h,obs in anchors]
        return sum(errors)/(2*sum(WEIGHTS.values()))+penalty*np.dot(d,d)
    o=minimize(objective,[0.,0.],method='L-BFGS-B',bounds=[(-2.5,2.5)]*2,options={'maxiter':80})
    if not o.success or not np.isfinite(o.x).all():raise ValueError(f'Calibration failed: {o.message}')
    return o.x,dict(objective_before=float(objective([0,0])),objective_after=float(o.fun))
def freeze(year):
    model=base()
    data={h:anchor(year,h) for h in HORIZONS}
    preds={h:model.predict_hazards(f,h) for h,f in data.items()}
    alts={'rolling':[(h,preds[h],observed(data[h],h)) for h in HORIZONS],
          'mature':[(h,preds[36][:,:h],observed(data[36],h)) for h in HORIZONS]}
    d=HERE/f'frozen_{year}';d.mkdir(exist_ok=False)
    r={}
    for method,items in alts.items():
        delta,m=estimate(items)
        records=[]
        for h,x,o in items:
            f=data[h] if method=='rolling' else data[36]
            records.append(dict(horizon=h,n=len(x),observed=o.tolist(),raw=mean_cif(x,[0,0]).tolist(),
                   calibrated=mean_cif(x,delta).tolist(),def_events=int((f.event.eq(1)&f.duration.le(h)).sum()),
                   prepay_events=int((f.event.eq(2)&f.duration.le(h)).sum())))
        r[method]=dict(offsets=delta.tolist(),anchors=records,**m)
    receipt=dict(test_vintage=year,report_cap=f'{year}-05',model_sha256=sha(BASE),
                 protocol_sha256=sha(HERE/'CALIBRATION_PROTOCOL.md'),runner_sha256=sha(HERE/'calibrate.py'),
                 loader_sha256=sha(SCALE/'cohort_loader.py'),
                 anchors={str(h):sha(HERE/f'calibration_{year}_{h}.json') for h in HORIZONS},
                 variants=r,holdout_rows_read_before_freeze=0)
    save(d/'receipt.json',receipt)
    print('CALIBRATORS_FROZEN',year,json.dumps(r),flush=True)

def get_loader():
    spec=importlib.util.spec_from_file_location('cohort_loader',SCALE/'cohort_loader.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def verify(year):
    f=HERE/f'frozen_{year}'/'receipt.json';r=json.loads(f.read_text())
    assert r['model_sha256']==sha(BASE) and r['protocol_sha256']==sha(HERE/'CALIBRATION_PROTOCOL.md')
    assert r['runner_sha256']==sha(HERE/'calibrate.py') and r['loader_sha256']==sha(SCALE/'cohort_loader.py')
    assert r['holdout_rows_read_before_freeze']==0
    return r
def boot_g(d,e,w):
    n=np.bincount(d,weights=w,minlength=37)
    c=np.bincount(d[e==0],weights=w[e==0],minlength=37)
    survival_base=np.cumsum(n[::-1])[::-1]-(n-c)
    factor=1-np.divide(c,survival_base,out=np.zeros_like(n),where=survival_base>0)
    return np.r_[1.,np.cumprod(factor[:-1])]
def boot_aj(d,e,w,cause):
    n=np.bincount(d,weights=w,minlength=37)
    c=np.bincount(d[e==cause],weights=w[e==cause],minlength=37)
    a=np.bincount(d[e>0],weights=w[e>0],minlength=37)
    at_risk=np.cumsum(n[::-1])[::-1]
    allhaz=np.divide(a,at_risk,out=np.zeros_like(n),where=at_risk>0)
    causehaz=np.divide(c,at_risk,out=np.zeros_like(n),where=at_risk>0)
    return np.dot(np.r_[1.,np.cumprod(1-allhaz[:-1])],causehaz)
def compare(truth,raw,cal,c,year):
    u,v=raw[:,35,c],cal[:,35,c]
    d=truth.duration.to_numpy(int);e=truth.event.to_numpy(int);n=len(d)
    terminal=e>0;mask=terminal|d.ge(36) if hasattr(d,'ge') else terminal|(d>=36)
    risk_month=np.where(terminal,d,36)
    residual=((e==c).astype(float)-v)**2-((e==c).astype(float)-u)**2
    def changes(w):
        o=boot_aj(d,e,w,c)
        a=np.dot(w,u)/n;b=np.dot(w,v)/n
        g=boot_g(d,e,w)[risk_month]
        keep=mask&(w>0)
        if np.any(g[keep]<.05): raise ValueError('IPCW bootstrap lacks support')
        q=np.zeros(n);q[keep]=w[keep]/g[keep]
        return np.array([abs(b-o)-abs(a-o),np.dot(q,residual)/n])
    pt=changes(np.ones(n))
    k=CensoringKM.fit(d,e)
    np.testing.assert_allclose(pt[0],abs(v.mean()-aj_incidence(d,e,36,c))-abs(u.mean()-aj_incidence(d,e,36,c)),atol=1e-12)
    np.testing.assert_allclose(pt[1],brier_score(v,d,e,36,c,k)-brier_score(u,d,e,36,c,k),atol=1e-12)
    gen=np.random.default_rng(952+year)
    bs=np.array([changes(np.bincount(gen.integers(0,n,n),minlength=n)) for _ in range(300)])
    lo,hi=np.quantile(bs,[.025,.975],axis=0)
    return dict(year=year,cause=c,n=n,delta_gap=pt[0],gap_lo=lo[0],gap_hi=hi[0],
                delta_brier=pt[1],brier_lo=lo[1],brier_hi=hi[1])

def score(year,path):
    rec=verify(year)
    loader=get_loader()
    loader.CFG=dict(loader.CFG,target_vintage=year,test_start=f'{year}-07-01',
           test_end_exclusive=f'{year+1}-07-01',min_file_reporting_date=f'{year+4}-05-01')
    f,audit=loader.load_test(path)
    h=base().predict_hazards(f,36)
    curves={'raw':hazards_to_curves(adjust(h,[0,0]))}
    for v,a in rec['variants'].items():curves[v]=hazards_to_curves(adjust(h,a['offsets']))
    rows=[];groups=[]
    for name,p in curves.items():
        np.testing.assert_allclose(p.sum(axis=2),1,atol=1e-11)
        assert np.all(np.diff(p[:,:,1:],axis=1)>=-1e-12)
        for q in evaluate(p,f).itertuples():
            pred=p[:,q.horizon-1,q.cause];o=aj_incidence(f.duration,f.event,q.horizon,q.cause)
            rows.append(dict(year=year,method=name,horizon=q.horizon,cause=q.cause,n=len(f),
                  predicted=float(pred.mean()),observed=o,abs_gap=abs(pred.mean()-o),brier=q.brier,auc=q.auc,status=q.status))
            raw=curves['raw'][:,q.horizon-1,q.cause]
            # Equal-size groups, identical across methods, preserving raw-score rank even at ties.
            grouper=pd.qcut(pd.Series(raw).rank(method='first'),5,labels=False).to_numpy()
            for idx in range(5):
                mask=grouper==idx
                groups.append(dict(year=year,method=name,horizon=q.horizon,cause=q.cause,group=idx+1,n=int(mask.sum()),
                   predicted=float(pred[mask].mean()),observed=aj_incidence(f.duration.to_numpy()[mask],f.event.to_numpy()[mask],q.horizon,q.cause)))
    p=pd.DataFrame(rows)
    assert len(p)==18 and set(p.status)=={'ok'} and p.brier.notna().all()
    compare_cols=[compare(f,curves['raw'],curves['rolling'],c,year) for c in (1,2)]
    success=bool(compare_cols[0]['gap_hi']<0 and compare_cols[1]['delta_brier']<=TOL)
    d=HERE/f'eval_{year}';d.mkdir(exist_ok=False)
    p.to_csv(d/'metrics.csv',index=False)
    pd.DataFrame(groups).to_csv(d/'groups.csv',index=False)
    pd.DataFrame(compare_cols).to_csv(d/'primary.csv',index=False)
    save(d/'evaluation_receipt.json',dict(audit=audit,meets_criteria=success,frozen_sha256=sha(HERE/f'frozen_{year}'/'receipt.json')))
    print('CAL_SCORE_OK',year,len(f),json.dumps(compare_cols),success,flush=True)

def selftest():
    h=np.tile([.97,.01,.02],(4,36,1))
    true=[.55,-.40]
    o=[(n,h[:,:n],mean_cif(h[:,:n],true)) for n in HORIZONS]
    a,_=estimate(o,penalty=0)
    np.testing.assert_allclose(a,true,atol=.00005)
    y=hazards_to_curves(adjust(h,a));np.testing.assert_allclose(y.sum(2),1)
    assert mean_cif(h,a)[0]>mean_cif(h,[0,0])[0]
    d=np.array([3,5,12,16,24,36]);e=np.array([0,1,2,0,1,0])
    w=np.array([3,2,0,4,1,3]);i=np.repeat(np.arange(len(d)),w)
    k=CensoringKM.fit(d[i],e[i]); np.testing.assert_allclose(boot_g(d,e,w),k.g_ge(np.arange(37)))
    for c in (1,2):np.testing.assert_allclose(boot_aj(d,e,w,c),aj_incidence(d[i],e[i],36,c))
    print('CALIBRATION_TESTS_OK',flush=True)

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
