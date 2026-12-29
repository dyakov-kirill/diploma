from pathlib import Path
import argparse, importlib.util, hashlib, json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from credit_scenarios.metrics import aj_incidence,brier_score,cumulative_auc,CensoringKM
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.models.curves import hazards_to_curves

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'freddie-refresh-2025'
CAL=HERE.parent/'freddie-recalibration'
MODEL=OLD/'frozen'/'refreshed.pkl'
def imp(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x);return x
cal=imp('calibration',CAL/'calibrate.py')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def matrix(f,h):
    m=MLPModel.load(MODEL)
    raw=cal.adjust(m.predict_hazards(f,h),[0,0])
    return hazards_to_curves(raw)[:,h-1,:]
def correct(p,d):
    p=np.asarray(p,dtype=float)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-10)
    if not any(d): return p.copy()
    # Direct monotone transform on the default coordinate; prepayment is conditional on no default.
    D=expit(logit(p[:,1])+d[0])
    Q=expit(logit(np.divide(p[:,2],1-p[:,1]))+d[1])
    p2=(1-D)*Q
    x=np.column_stack(((1-D)*(1-Q),D,p2))
    np.testing.assert_allclose(x.sum(1),1,atol=1e-12)
    assert np.isfinite(x).all() and (x>=0).all()
    return x
def observed(f,h,c):return float(aj_incidence(f.duration,f.event,h,c))
def fit_delta(fun,target):
    lo,hi=fun(-1.2),fun(1.2)
    if target<=lo:return -1.2
    if target>=hi:return 1.2
    return float(brentq(lambda z:fun(z)-target,-1.2,1.2))
def fitted_offset(f,p,h):
    o,pay=[observed(f,h,c) for c in (1,2)]
    a=fit_delta(lambda z:float(correct(p,[z,0])[:,1].mean()),o)
    b=fit_delta(lambda z:float(correct(p,[a,z])[:,2].mean()),pay)
    return [a,b]
def metrics(f,p,h):
    d=f.duration;e=f.event;k=CensoringKM.fit(d,e)
    return {str(c):dict(observed=observed(f,h,c),predicted=float(p[:,c].mean()),
         brier=float(brier_score(p[:,c],d,e,h,c,k)),auc=float(cumulative_auc(p[:,c],d,e,h,c,k)),
         events=int((e.eq(c)&d.le(h)).sum())) for c in (1,2)}
def is_safe(base,t):
    g=lambda z:abs(z['observed']-z['predicted'])
    a,b=base['1'],base['2'];x,y=t['1'],t['2']
    return (g(x)<=g(a) and g(y)<=g(b) and (g(x)<g(a) or g(y)<g(b))
            and x['brier']-a['brier']<=.00005 and y['brier']-b['brier']<=.001)
def load(vintage,start,end,cap,h):
    l=imp('bounded_loader',CAL/'calendar_loader.py')
    l.CFG=dict(l.CFG,target_vintage=vintage,test_start=start,test_end_exclusive=end,
              min_file_reporting_date=cap+'-01',raw_cap=cap.replace('-',''),max_followup=h)
    f,audit=l.load_test(Path.home()/'Downloads'/f'sample_{vintage}.zip')
    assert (f.prediction_date.dt.to_period('M')+f.duration-1).le(pd.Period(cap,'M')).all()
    assert pd.Period(end,'M')-1+(h-1)<=pd.Period(cap,'M')
    assert f.duration.max()==h
    return f,audit
def freeze():
    previous=json.loads((OLD/'frozen'/'receipt.json').read_text())
    assert previous['new_sha256']==sha(MODEL)
    all_fits={}
    for h,months in [(6,('2024-07-01','2025-01-01','2024-11-01')),
                      (12,('2024-01-01','2024-07-01','2024-05-01'))]:
        st,end,split=months
        f,audit=load(2024,st,end,'2025-05',h)
        left=f.loc[f.prediction_date.lt(split)]
        right=f.loc[f.prediction_date.ge(split)]
        if min(len(left),len(right))<1001:
            dates=sorted(f.prediction_date.unique())
            opts=[(abs(f.prediction_date.ge(d).mean()-1/3),d) for d in dates
                  if f.prediction_date.ge(d).sum()>1000 and f.prediction_date.lt(d).sum()>1000]
            if not opts: raise ValueError('Insufficient historical guard')
            split=str(pd.Timestamp(min(opts)[1]).date())
            left=f.loc[f.prediction_date.lt(split)];right=f.loc[f.prediction_date.ge(split)]
        assert set(left.loan_id).isdisjoint(right.loan_id)
        p=matrix(left,h);d=fitted_offset(left,p,h)
        q=matrix(right,h);base=metrics(right,q,h)
        scale=0.; diagnostics=[]
        for a in (1.,.5,.25):
            z=metrics(right,correct(q,np.asarray(d)*a),h)
            passes=is_safe(base,z);diagnostics.append(dict(shrinkage=a,passed=bool(passes),metrics=z))
            if passes and scale==0:scale=a
        all_fits[str(h)]=dict(horizon=h,fit_n=len(left),guard_n=len(right),guard_start=split,offsets_raw=d,
            shrinkage=scale,offsets_applied=(np.asarray(d)*scale).tolist(),historic_guard_raw=base,attempts=diagnostics,
            base_rates=[observed(left,h,1),observed(left,h,2)],audit=audit)
        print('RANK_CAL_FIT',h,len(left),len(right),d,scale,flush=True)
    p=HERE/'frozen.json'
    if p.exists(): raise ValueError('Refusing to overwrite frozen receipt')
    save(p,dict(fits=all_fits,model_sha256=sha(MODEL),protocol_sha256=sha(HERE/'PROTOCOL.md'),
               runner_sha256=sha(HERE/'rank_calibration.py'),loader_sha256=sha(CAL/'calendar_loader.py'),
               test_outcomes_read_before_freeze=False))
    print('RANK_CAL_FROZEN',flush=True)
def verify():
    r=json.loads((HERE/'frozen.json').read_text())
    for k,path in [('model_sha256',MODEL),('protocol_sha256',HERE/'PROTOCOL.md'),
                   ('runner_sha256',HERE/'rank_calibration.py'),('loader_sha256',CAL/'calendar_loader.py')]:
        assert r[k]==sha(path)
    assert r['test_outcomes_read_before_freeze'] is False
    return r
def intervals(f,a,b,h):
    d=f.duration.to_numpy(int);e=f.event.to_numpy(int);n=len(d)
    terminal=e>0;k=terminal|(d>=h);time=np.where(terminal,d,h)
    rng=np.random.default_rng(4135+h)
    labels=np.column_stack([e==1,e==2]); res=(labels-b[:,1:])**2-(labels-a[:,1:])**2
    def changes(w):
        rates=np.array([cal.boot_aj(d,e,w,c) for c in (1,2)])
        x=w@a[:,1:]/n;y=w@b[:,1:]/n
        gap=np.abs(y-rates)-np.abs(x-rates)
        g=cal.boot_g(d,e,w)[time];keep=k&(w>0)
        if np.any(g[keep]<.05): raise ValueError('Insufficient censoring support')
        vw=np.zeros(n);vw[keep]=w[keep]/g[keep]
        return np.r_[gap,vw@res/n]
    pt=changes(np.ones(n))
    k0=CensoringKM.fit(d,e)
    check=[brier_score(b[:,c],d,e,h,c,k0)-brier_score(a[:,c],d,e,h,c,k0) for c in (1,2)]
    np.testing.assert_allclose(pt[2:],check,atol=1e-12)
    boot=np.array([changes(np.bincount(rng.integers(0,n,n),minlength=n)) for _ in range(300)])
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    return {k:dict(delta=float(pt[i]),lo=float(lo[i]),hi=float(hi[i])) for i,k in enumerate(['gap1','gap2','brier1','brier2'])}
def score():
    freeze=verify()
    out={}
    for h,end,cap in [(6,'2026-01-01','2026-05'),(12,'2025-08-01','2026-06')]:
        f,audit=load(2025,'2025-07-01',end,cap,h)
        a=matrix(f,h)
        b=correct(a,freeze['fits'][str(h)]['offsets_applied'])
        raw,updated=metrics(f,a,h),metrics(f,b,h)
        assert np.isclose(raw['1']['auc'],updated['1']['auc'],atol=1e-10)
        ci=intervals(f,a,b,h)
        ok=bool(ci['gap1']['hi']<0 and ci['gap2']['hi']<0 and ci['brier1']['delta']<=0 and ci['brier2']['delta']<=.001)
        out[str(h)]=dict(n=len(f),audit=audit,raw=raw,corrected=updated,comparison=ci,meets_primary=ok)
        print('RANK_CAL_EVAL',h,len(f),json.dumps(out[str(h)]),flush=True)
    d=HERE/'results';d.mkdir(exist_ok=False)
    save(d/'evaluation.json',out)
    print('RANK_CAL_SCORE_OK',flush=True)
def selftest():
    p=np.array([[.70,.10,.20],[.8,.05,.15],[.65,.20,.15]])
    r=correct(p,[.75,-.4])
    np.testing.assert_allclose(r.sum(1),1)
    assert np.array_equal(np.argsort(p[:,1]),np.argsort(r[:,1]))
    assert np.array_equal(correct(p,[0,0]),p)
    assert pd.Period('2025-07','M')+11==pd.Period('2026-06','M')
    print('RANK_CAL_PROTOCOL_TESTS_OK',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['selftest','freeze','score'])
    q=a.parse_args()
    {'selftest':selftest,'freeze':freeze,'score':score}[q.action]()
