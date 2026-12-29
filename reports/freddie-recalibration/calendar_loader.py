"""Frozen-date validation for the Freddie Mac 2016 vintage."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import argparse, hashlib, io, json
import numpy as np
import pandas as pd
from scipy.special import softmax
from credit_scenarios.adaptation import fit_adapter
from credit_scenarios.events import build_events
from credit_scenarios.metrics import CensoringKM, aj_incidence, brier_score, evaluate, calibration_table
from credit_scenarios.models.baseline import BaselineModel
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.splits import asof

HOME=Path(__file__).resolve().parent
ROLL=HOME.parent/'freddie-rolling-2026-12-10'
FROZEN=HOME/'frozen'
MODELS={'baseline':BaselineModel,'mlp':MLPModel}
CFG=json.loads((HOME/'protocol.json').read_text())
MODEL_SAMPLE=pd.DataFrame([{'fico':720.,'ltv':80.,'rate':4.25,'loan_age_at_prediction':1.}])

def file_hash(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(path,x): path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def date_slice(f,k,start,end): return f.loc[f[k].ge(pd.Timestamp(start))&f[k].lt(pd.Timestamp(end))].copy()
def window(f,w):
    x=asof(f,CFG['last_report'])
    late=x.duration.gt(w)
    x.loc[late,'duration']=w; x.loc[late,'event']=0
    return x
def test_subset(f):
    return date_slice(f.loc[f.vintage.eq(CFG['target_vintage'])],'prediction_date',CFG['test_start'],CFG['test_end_exclusive'])
def apply(h,ad):
    return softmax(np.log(np.clip(h,1e-15,1))+np.r_[0.,ad['delta']],axis=2)
def stage_manifest(root,names):
    return {str(name):file_hash(root/name) for name in names}
def verify():
    receipt=json.loads((FROZEN/'receipt.json').read_text())
    for name,value in receipt['frozen_hashes'].items():
        if file_hash(FROZEN/name)!=value: raise ValueError(f'Frozen artifact differs: {name}')
    if file_hash(HOME/'protocol.json')!=receipt['protocol_sha256'] or file_hash(HOME/'forward.py')!=receipt['runner_sha256']:
        raise ValueError('Frozen protocol or runner changed; do not score before documenting the change')
    for model,cls in MODELS.items():
        h=cls.load(FROZEN/f'{model}.pkl').predict_hazards(MODEL_SAMPLE,36)
        assert np.allclose(h.sum(axis=2),1,atol=1e-6) and np.isfinite(h).all()
    demo=pd.read_csv(FROZEN/'demo.csv')
    assert len(demo)==36*3 and np.allclose(demo[['survival','default','prepayment']].sum(axis=1),1)
    assert (FROZEN/'demo.png').stat().st_size>10000
    print('FROZEN_VERIFIED',receipt['freeze_date'],flush=True)
    return receipt
def demo(model,ad):
    h=model.predict_hazards(MODEL_SAMPLE,36)
    forecasts={}
    for method in ('base','fixed','adaptive'):
        forecasts[method]=hazards_to_curves(h if method=='base' else apply(h,ad['mlp'][f'{method}_12']))[0]
    rows=pd.concat([pd.DataFrame({'variant':key,'month':np.arange(1,37),'survival':arr[:,0],
                   'default':arr[:,1],'prepayment':arr[:,2]}) for key,arr in forecasts.items()],ignore_index=True)
    rows.to_csv(FROZEN/'demo.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,(left,right)=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained')
    styles=[('#222222','-','Без поправки'),('#307e98',':','Постоянный штраф'),('#a33c71','--','Адаптивный штраф')]
    t=np.arange(1,37)
    for (key,curve),(color,ls,label) in zip(forecasts.items(),styles):
        left.plot(t,curve[:,1],label=label,c=color,ls=ls,lw=2)
        right.plot(t,curve[:,2],label=label,c=color,ls=ls,lw=2)
        for ax,s in [(left,1),(right,2)]:
            ax.plot([12,24,36],curve[[11,23,35],s],linestyle='none',marker='o',ms=3,c=color)
    for ax,title in ((left,'Дефолт 90+ дней'),(right,'Полное досрочное погашение')):
        ax.set(title=title,xlabel='Месяцы от начала наблюдения',xticks=[0,12,24,36],ylim=(0,None))
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    right.legend(frameon=False,fontsize=8)
    fig.suptitle('Демонстрационный прогноз • вымышленный кредит',fontweight='bold')
    left_36=forecasts['base'][35,0]
    fig.supxlabel(f'FICO 720 · LTV 80% · ставка 4,25%. Без поправки вероятность ни одного из двух событий к 36 мес.: {left_36:.1%}',fontsize=9)
    fig.savefig(FROZEN/'demo.png',dpi=145);plt.close(fig)

def freeze():
    if FROZEN.exists(): raise ValueError('Frozen folder already exists; verify it rather than overwrite it')
    data=[pd.read_csv(ROLL/'local_cache'/f'canonical_{y}.csv.gz',parse_dates=['prediction_date'])
          for y in [*CFG['base_vintages'],CFG['adapt_vintage']]]
    past,adapt=pd.concat(data[:-1],ignore_index=True),data[-1]
    assert set(past.loan_id).isdisjoint(adapt.loan_id) and past.loan_id.is_unique
    past=asof(past,CFG['last_report']).sort_values(['prediction_date','loan_id'])
    stop=past.prediction_date.iloc[int(.8*len(past))]
    val=past.loc[past.prediction_date.ge(stop)]
    tr=past.loc[past.prediction_date.lt(stop)]
    if len(tr)>CFG['train_max']:
        tr=tr.sample(n=CFG['train_max'],random_state=CFG['train_seed']).sort_values('loan_id')
    assert set(tr.loan_id).isdisjoint(val.loan_id) and tr.duration.max()>=36
    ad=date_slice(adapt,'prediction_date',CFG['cal_start'],CFG['cal_end_exclusive'])
    assert len(ad)>0
    chosen=ROLL/'results'/'chosen_settings.json'
    chosen_cfg=json.loads(chosen.read_text())
    FROZEN.mkdir(exist_ok=False)
    ads={}
    details={'freeze_date':CFG['freeze_date'],'latest_input_report':CFG['last_report'],
             'training_n':len(tr),'validation_n':len(val),'adaptation_n':len(ad),'test_rows_read':0,
             'protocol_sha256':file_hash(HOME/'protocol.json'),'protocol_text_sha256':file_hash(HOME/'PROTOCOL.md'),
             'runner_sha256':file_hash(HOME/'forward.py'),'historical_configs_sha256':file_hash(chosen),
             'prior_data_receipt_sha256':{str(y):file_hash(ROLL/'local_cache'/f'audit_{y}.json') for y in [*CFG['base_vintages'],CFG['adapt_vintage']]}}
    print('FITTING_FROZEN',len(tr),len(val),len(ad),flush=True)
    for name,cls in MODELS.items():
        model=cls().fit(tr,epochs=180 if name=='baseline' else 30,validation=val,
                        **({'patience':6} if name=='mlp' else {}))
        model.save(FROZEN/f'{name}.pkl')
        ads[name]={}
        for w in CFG['windows']:
            sample=window(ad,w)
            for variant in ('fixed','adaptive'):
                p,s=chosen_cfg[f'{name}_{variant}']
                x=fit_adapter(model,sample,adaptive=variant=='adaptive',regularization=p,strength=s)
                ads[name][f'{variant}_{w}']=dict(delta=x.delta.tolist(),counts=list(map(int,x.counts)),status=x.status,
                                            penalty=p,strength=s,n=len(sample))
            print(name,w,ads[name][f'adaptive_{w}']['counts'],flush=True)
    write_json(FROZEN/'adapters.json',ads)
    demo(MLPModel.load(FROZEN/'mlp.pkl'),ads)
    details['frozen_hashes']=stage_manifest(FROZEN,['baseline.pkl','mlp.pkl','adapters.json','demo.csv','demo.png'])
    write_json(FROZEN/'receipt.json',details)
    verify()

def local_files(z,year):
    orig=f'sample_orig_{year}.txt'; choices=[f'sample_perf_{year}.txt',f'sample_svcg_{year}.txt']
    names=z.namelist()
    perf=[n for n in choices if names.count(n)==1]
    if names.count(orig)!=1 or len(perf)!=1 or sum(names.count(n) for n in choices)!=1:
        raise ValueError('Expected exactly one origination and one sample performance text member')
    def width(n):
        with z.open(n) as f: return f.readline().rstrip(b'\r\n').count(b'|')+1
    widths=(width(orig),width(perf[0]))
    layouts={(31,35):27,(32,32):28}
    if widths not in layouts: raise ValueError(f'Unknown extract layout {widths}; review the source layout before scoring')
    return orig,perf[0],layouts[widths],widths

def load_test(path, require_support=True):
    year=CFG['target_vintage']
    if path.name!=f'sample_{year}.zip': raise ValueError('Expected the named, untreated test vintage archive')
    with ZipFile(path) as z:
        o_name,p_name,flag,widths=local_files(z,year)
        with z.open(o_name) as f:
            names={0:'fico',1:'first',11:'ltv',12:'rate',19:'loan_id',flag:'relief'}
            o=pd.read_csv(f,sep='|',header=None,usecols=list(names),dtype=str,keep_default_na=False).rename(columns=names)
        for c in o: o[c]=o[c].str.strip()
        if o.loan_id.duplicated().any() or not o.loan_id.str.fullmatch(rf'[FA]{year%100:02d}Q[1-4]\d{{7}}').all():
            raise ValueError('Unexpected IDs or duplicate origination rows')
        if not o.relief.isin(['','Y','N']).all(): raise ValueError('Unknown refinance flag')
        o['first']=pd.to_datetime(o['first'],format='%Y%m')
        orig_n=len(o)
        o=date_slice(o,'first',CFG['test_start'],CFG['test_end_exclusive'])
        ids=set(o.loan_id); chunks=[]; max_month=''
        with z.open(p_name) as f:
            names={0:'loan_id',1:'period',3:'delinquency',4:'loan_age',5:'remaining_term',7:'mod',8:'zero_balance_code'}
            it=pd.read_csv(f,sep='|',header=None,usecols=list(names),dtype=str,keep_default_na=False,chunksize=250000)
            for chunk in it:
                chunk=chunk.rename(columns=names)
                chunk.loan_id=chunk.loan_id.str.strip()
                x=chunk.loc[chunk.loan_id.isin(ids)].copy()
                if not x.empty:
                    for c in x.columns.drop('loan_id'): x[c]=x[c].str.strip()
                    max_month=max(max_month,x.period.max())
                    if 'raw_cap' in CFG:
                        x=x.loc[x.period.le(CFG['raw_cap'])].copy()
                    if not x.empty:
                        chunks.append(x)
    if not chunks: raise ValueError('No performance histories matched eligible origination records')
    if require_support and max_month<pd.Timestamp(CFG['min_file_reporting_date']).strftime('%Y%m'):
        raise ValueError('Archive does not reach the predeclared 36-month reporting month')
    p=pd.concat(chunks,ignore_index=True)
    if p.duplicated(['loan_id','period']).any(): raise ValueError('Duplicate loan-month')
    p=p.merge(o,on='loan_id',validate='many_to_one')
    for c in ['fico','ltv','rate','loan_age','remaining_term']: p[c]=pd.to_numeric(p[c],errors='coerce')
    is_high=p.ltv.between(106,998)
    revised=p.loan_id.str[4].isin(['2','3','4']) & (year==2018)
    if year>2018: revised=p.loan_id.notna()
    if (is_high&p.relief.ne('Y')&~revised).any(): raise ValueError('Unexpected high LTV without refinance flag')
    p['fico']=p.fico.where(p.fico.between(300,850))
    p['ltv']=p.ltv.where(p.ltv.between(6,105)|(p.relief.eq('Y')&p.ltv.between(81,998))|(revised&p.ltv.between(1,998)))
    p['rate']=p.rate.where(p.rate.between(.01,30))
    p['month']=pd.to_datetime(p.period,format='%Y%m')
    p=p.sort_values(['loan_id','month'],kind='stable')
    first=p.drop_duplicates('loan_id')
    okay=(first.loan_age.eq(0)&first.delinquency.isin(['0','00'])&first.zero_balance_code.isin(['','0','00'])
          &first['mod'].eq('')&(first.month+pd.offsets.MonthBegin(1)).eq(first['first']))
    ids0=set(first.loc[okay,'loan_id'])
    p=p.loc[p.loan_id.isin(ids0)&p.month.ge(p['first'])].copy()
    rel=(p.month.dt.year-p['first'].dt.year)*12+p.month.dt.month-p['first'].dt.month
    p=p.loc[rel.between(0,CFG.get("max_followup",36)-1)].copy(); p['relative']=rel.loc[p.index]
    p=p.loc[p.groupby('loan_id',sort=False).relative.transform('min').eq(0)].copy()
    p['origination_date']=pd.to_datetime(p.loan_id.str[4].map(lambda q:f'{year}-{int(q)*3-2:02d}-01'))
    p['feature_date']=p['first'];p['history_complete']=True
    p['delinquency']=pd.to_numeric(p.delinquency,errors='coerce')
    outcome=build_events(p)
    truth=test_subset(outcome.loans.assign(vintage=year))
    if truth.empty or not truth.loan_id.is_unique: raise ValueError('No valid test records')
    audit=dict(archive_sha256=file_hash(path),widths=widths,origination_n=orig_n,target_entry_n=len(o),
               eligible_age0_n=len(ids0),included_n=len(truth),end_of_file_month=max_month,
               excluded_reasons=outcome.audit.reason.value_counts().to_dict(),events=truth.event.value_counts().to_dict())
    return truth,audit

def bootstrap(a,b,truth,cause):
    rng=np.random.default_rng(CFG['bootstrap_seed']); n=len(truth)
    d=truth.duration.to_numpy(); e=truth.event.to_numpy()
    km=CensoringKM.fit(d,e)
    def score(p,d,e,km): return brier_score(p,d,e,36,cause,km)
    effect=score(a,d,e,km)-score(b,d,e,km)
    arr=[]
    for _ in range(CFG['bootstrap_reps']):
        i=rng.integers(0,n,n); bd,be=d[i],e[i]; bk=CensoringKM.fit(bd,be)
        val=score(a[i],bd,be,bk)-score(b[i],bd,be,bk)
        if np.isfinite(val): arr.append(val)
    if len(arr)<.95*CFG['bootstrap_reps']: return effect,np.nan,np.nan
    return (effect,*np.quantile(arr,[.0125,.9875]))

def evaluate_archive(path,dest):
    rec=verify()
    truth,audit=load_test(path)
    km=CensoringKM.fit(truth.duration,truth.event)
    rows=[]; cal=[]; primary=[]
    ads=json.loads((FROZEN/'adapters.json').read_text())
    for name,cls in MODELS.items():
        raw=cls.load(FROZEN/f'{name}.pkl').predict_hazards(truth,36)
        curve_map={'base':hazards_to_curves(raw)}
        curve_map.update({k:hazards_to_curves(apply(raw,ad)) for k,ad in ads[name].items()})
        for method,curves in curve_map.items():
            assert np.allclose(curves.sum(axis=2),1,atol=1e-6)
            for q in evaluate(curves,truth,km,horizons=tuple(CFG['horizons'])).itertuples():
                p=curves[:,q.horizon-1,q.cause]
                row=dict(model=name,variant=method,horizon=q.horizon,cause=q.cause)
                rows.append(dict(**row,n=len(truth),brier=q.brier,auc=q.auc,status=q.status,mean_predicted=float(p.mean()),
                                 observed=aj_incidence(truth.duration,truth.event,q.horizon,q.cause),
                                 observed_events=int((truth.event.eq(q.cause)&truth.duration.le(q.horizon)).sum())))
                if q.horizon==36:
                    cal.extend(dict(**row,**d) for d in calibration_table(p,truth.duration,truth.event,36,q.cause).to_dict('records'))
        if name=='mlp':
            for c in (1,2):
                value,lo,hi=bootstrap(curve_map['adaptive_12'][:,35,c],curve_map['fixed_12'][:,35,c],truth,c)
                primary.append(dict(cause=c,delta_brier=value,lo=lo,hi=hi))
    dest.mkdir(exist_ok=False,parents=True)
    assert len(rows)==84 and len(primary)==2
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    pd.DataFrame(cal).to_csv(dest/'calibration.csv',index=False)
    pd.DataFrame(primary).to_csv(dest/'primary.csv',index=False)
    win=all(np.isfinite(p['hi']) and p['hi']<0 for p in primary)
    write_json(dest/'evaluation_receipt.json',dict(audit=audit,reference_receipt_sha=file_hash(FROZEN/'receipt.json'),
                                                  verified_frozen_date=rec['freeze_date'],primary_both_win=win))
    print('EVALUATION_OK',len(truth),'primary_win_both',win,flush=True)

def selftest():
    from tempfile import TemporaryDirectory
    x=pd.DataFrame(dict(loan_id=list('abcd'),prediction_date=pd.to_datetime(['2015-06-01','2015-06-01','2015-06-01','2016-06-01']),duration=[3,4,36,5],event=[1,2,1,1]))
    a=window(x,3).set_index('loan_id')
    assert tuple(a.loc['a',['duration','event']])==(3,1) and tuple(a.loc['b',['duration','event']])==(3,0)
    assert 'd' not in a.index and window(x,36).set_index('loan_id').loc['c','duration']==12
    x=x.assign(vintage=[2016,2016,2015,2016],prediction_date=pd.to_datetime(['2016-07-01','2017-07-01','2016-08-01','2016-06-01']))
    assert test_subset(x).loan_id.tolist()==['a']
    for orig_width,perf_width,relief,perf_member in [(31,35,27,'perf'),(32,32,28,'svcg')]:
        with TemporaryDirectory() as d:
            p=Path(d)/'sample_2016.zip'; part=['']*orig_width
            for i,j in {0:'720',1:'201607',11:'115',12:'4.25',19:'F16Q20000001',relief:'Y'}.items(): part[i]=j
            perf=[]
            for date,age,dq in [('201606','0','00'),('201607','1','00'),('201608','2','03')]:
                line=['']*perf_width
                for i,j in {0:'F16Q20000001',1:date,3:dq,4:age,5:'358'}.items(): line[i]=j
                perf.append('|'.join(line))
            with ZipFile(p,'w') as z:
                z.writestr('sample_orig_2016.txt','|'.join(part)+'\n')
                z.writestr(f'sample_{perf_member}_2016.txt','\n'.join(perf)+'\n')
            truth,audit=load_test(p,require_support=False)
            check=truth.iloc[0]
            assert check.event==1 and check.duration==2 and check.ltv==115 and audit['widths']==(orig_width,perf_width)
            try: load_test(p)
            except ValueError as e: assert '36-month' in str(e)
            else: raise AssertionError('short follow-up slipped through')
    print('FORWARD_PROTOCOL_TESTS_OK',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['selftest','freeze','verify','evaluate'])
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--output',type=Path,default=HOME/'test_results')
    ns=parser.parse_args()
    if ns.action=='selftest': selftest()
    elif ns.action=='freeze': freeze()
    elif ns.action=='verify': verify()
    elif ns.archive is not None and ns.archive.is_file(): evaluate_archive(ns.archive,ns.output)
    else: parser.error('evaluate requires --archive /path/to/sample_2016.zip')

if __name__=='__main__': main()
