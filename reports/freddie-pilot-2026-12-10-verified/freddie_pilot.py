"""Read-only Freddie Mac pilot. Run from repo: PYTHONPATH=src python -B pilot.py [new report dir]."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import json, sys, time
import numpy as np
import pandas as pd
from credit_scenarios.events import build_events
from credit_scenarios.splits import asof, split_ids
from credit_scenarios.models.baseline import BaselineModel
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.adaptation import fit_adapter
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.metrics import evaluate, aj_incidence, paired_brier_interval

def parse(z, member, expected, columns, chunksize=None):
    with z.open(member) as f:
        first=f.readline().rstrip(b'\r\n')
    if first.count(b'|')+1 != expected:
        raise ValueError(f'{member}: unexpected number of columns')
    with z.open(member) as f:
        it=pd.read_csv(f,sep='|',header=None,usecols=list(columns),dtype=str,
                       keep_default_na=False, chunksize=chunksize)
        for t in (it if chunksize else [it]):
            t=t.rename(columns=columns)
            if chunksize:
                t['loan_id']=t.loan_id.str.strip()
            else:
                for k in t: t[k]=t[k].str.strip()
            yield t

def load(year, budget=10000):
    with ZipFile(f'sample_{year}.zip') as z:
        o_name=f'sample_orig_{year}.txt'
        p_name=f'sample_perf_{year}.txt'
        orig=next(parse(z,o_name,31,{0:'fico',1:'first',3:'maturity',11:'ltv',12:'rate',19:'loan_id',27:'relief'}))
        if not orig.relief.isin(['','Y','N']).all(): raise ValueError('unexpected archive-specific refinance flag')
        if ((pd.to_numeric(orig.ltv,errors='coerce').between(106,998)) & orig.relief.ne('Y')).any(): raise ValueError('high LTV not matched to archive refinance flag')
        if orig.loan_id.duplicated().any(): raise ValueError('duplicate origination loan ID')
        population=len(orig)
        valid=orig.loan_id.str.fullmatch(r'[FA]\d{2}Q[1-4]\d{7}')
        if not valid.all(): raise ValueError('unexpected vintage ID format')
        assert orig.loan_id.str[1:3].eq(str(year)[-2:]).all()
        orig=orig.sample(n=min(budget,population),random_state=42+year).copy()
        ids=set(orig.loan_id)
        row_counts=0
        matches=[]
        for c in parse(z,p_name,35,{0:'loan_id',1:'period',3:'delinquency',4:'loan_age',5:'remaining_term',7:'mod',8:'zero_balance_code'},250000):
            row_counts+=len(c)
            selected=c.loc[c.loan_id.isin(ids)].copy()
            for k in selected.columns.drop('loan_id'): selected[k]=selected[k].str.strip()
            matches.append(selected)
    a=pd.concat(matches,ignore_index=True)
    if a.duplicated(['loan_id','period']).any(): raise ValueError('duplicate performance loan-month')
    a=a.merge(orig,on='loan_id',validate='many_to_one')
    for col in ['fico','ltv','rate','loan_age','remaining_term']:
        a[col]=pd.to_numeric(a[col],errors='coerce')
    a['fico']=a.fico.where(a.fico.between(300,850))
    a['ltv']=a.ltv.where(a.ltv.between(6,105) | (a.relief.eq('Y') & a.ltv.between(81,998)))
    a['rate']=a.rate.where(a.rate.between(0.01,30))
    a['month']=pd.to_datetime(a.period,format='%Y%m')
    a['first']=pd.to_datetime(a['first'],format='%Y%m',errors='coerce')
    a=a.sort_values(['loan_id','month'],kind='stable')
    first_row=a.drop_duplicates('loan_id')
    first_payment=first_row['month']+pd.offsets.MonthBegin(1)
    eligible=first_row.loan_age.eq(0)&first_row.delinquency.isin(['0','00'])&first_row.zero_balance_code.isin(['','0','00'])&first_row['mod'].eq('')&first_payment.eq(first_row['first'])
    ids0=set(first_row.loc[eligible,'loan_id'])
    matched_ids=a.loan_id.nunique()
    # The age-zero snapshot is the pre-entry evidence, not a month exposed to events.
    a=a.loc[a.loan_id.isin(ids0)&a.month.ge(a['first'])].copy()
    a['relative_month']=(a.month.dt.year-a['first'].dt.year)*12+a.month.dt.month-a['first'].dt.month
    a=a.loc[a.relative_month.between(0,35)].copy()
    first_observed=a.groupby('loan_id',sort=False).relative_month.transform('min')
    a=a.loc[first_observed.eq(0)].copy()
    vintage=a.loan_id.str[1:5].map(lambda v: f'20{v[:2]}-{int(v[3])*3-2:02d}-01')
    # Exact note date is not needed; the guide encodes vintage year/quarter in loan ID.
    a['origination_date']=pd.to_datetime(vintage)
    a['feature_date']=a['first']
    high_ltv_ids=set(a.loc[a.ltv.gt(105),'loan_id'])
    a['history_complete']=True
    a['delinquency']=pd.to_numeric(a.delinquency,errors='coerce')
    result=build_events(a)
    out=result.loans.assign(vintage=year)
    audit=dict(vintage=year,origination_rows=population,performance_rows=row_counts,sampled=len(orig),
               matched=matched_ids,age_zero_eligible=len(ids0),complete_entry=a.loan_id.nunique(),
               included=len(out),events={int(k):int(v) for k,v in out.event.value_counts().items()},
               censor_reasons={str(k):int(v) for k,v in out.loc[out.event.eq(0),'stop_reason'].value_counts().items()},
               excluded={str(k):int(v) for k,v in result.audit.reason.value_counts().items()},
               median_duration=float(out.duration.median()), high_ltv_included=int(out.loan_id.isin(high_ltv_ids).sum()),
               missing={k:int(out[k].isna().sum()) for k in ['fico','ltv','rate']})
    print('AUDIT',json.dumps(audit),flush=True)
    return out,audit

def main():
    np.random.seed(42)
    pairs=[load(y) for y in range(2010,2016)]
    loans=pd.concat([x[0] for x in pairs],ignore_index=True)
    assert loans.loan_id.is_unique
    tr=asof(loans.loc[loans.vintage.le(2011)],'2013-11')
    va=asof(loans.loc[loans.vintage.isin([2012,2013])],'2013-11')
    c14=loans.loc[loans.vintage.eq(2014)].copy()
    cal_ids,test_ids=split_ids(c14.loan_id,seed=42)
    cals=c14.loc[c14.loan_id.isin(cal_ids)].copy()
    # Six complete months at most and never use a report after November 2014 (allow a reporting lag).
    cals=asof(cals,'2014-11')
    late=cals.duration.gt(6)
    cals.loc[late,'event']=0
    cals.loc[late,'duration']=6
    tests={'2014_same_vintage_retrospective':c14.loc[c14.loan_id.isin(test_ids)].copy(),
           '2015_later_vintage':loans.loc[loans.vintage.eq(2015)&loans.prediction_date.gt(pd.Timestamp('2014-12-01'))].copy()}
    parts={'train_2010_2011':tr,'validation_2012_2013':va,'adaptation_2014':cals,**tests}
    for k,t in parts.items():
        print('SPLIT',k,len(t),dict(t.event.value_counts()),'entry',str(t.prediction_date.min().date()),str(t.prediction_date.max().date()),flush=True)
    for i,a in enumerate(parts.values()):
        for b in list(parts.values())[i+1:]: assert not set(a.loan_id)&set(b.loan_id)
    metrics=[]; adapter_info={}; observed=[]; intervals=[]; fit_info={}
    for split,t in tests.items():
        for h in (12,24,36):
            for cause in (1,2):
                observed.append(dict(split=split,horizon=h,cause=cause,n=len(t),
                                     observed=aj_incidence(t.duration,t.event,h,cause),
                                     observed_events=int(np.count_nonzero(t.event.eq(cause)&t.duration.le(h))),
                                     censored_before=int(np.count_nonzero(t.event.eq(0)&t.duration.lt(h)))))
    models={}
    for name,obj,epochs in [('baseline',BaselineModel(),180),('mlp',MLPModel(),45)]:
        start=time.monotonic()
        model=obj.fit(tr,epochs=epochs,validation=va)
        models[name]=model
        fit_info[name]=dict(seconds=round(time.monotonic()-start,2),loss_first=model.training_loss[0],
              loss_min=min(model.training_loss),loss_last=model.training_loss[-1],epochs_recorded=len(model.training_loss),
              optimization_status=getattr(model,'optimization_status',None))
        print('FIT',name,json.dumps(fit_info[name]),flush=True)
        variants={'base':None,'fixed':fit_adapter(model,cals,adaptive=False),
                  'adaptive':fit_adapter(model,cals,adaptive=True)}
        adapter_info[name]={k:dict(status=v.status,counts=list(map(int,v.counts)),delta=v.delta.tolist())
                            for k,v in variants.items() if v is not None}
        print('ADAPTER',name,json.dumps(adapter_info[name]),flush=True)
        for key,t in tests.items():
            raw=model.predict_hazards(t,36)
            cs={}
            for variant,adapter in variants.items():
                curves=hazards_to_curves(raw if adapter is None else adapter.transform(raw))
                assert np.allclose(curves.sum(axis=2),1,atol=1e-6)
                assert np.all(np.diff(curves[:,:,1:],axis=1)>=0)
                cs[variant]=curves
                result=evaluate(curves,t).assign(split=key,model=name,variant=variant)
                result['mean_predicted']=[curves[:,h-1,c].mean() for h,c in zip(result.horizon,result.cause)]
                metrics.append(result)
            if key=='2015_later_vintage':
                for h in [12,24,36]:
                    for cause in [1,2]:
                        for ref in ('base','fixed'):
                            lo,hi=paired_brier_interval(cs['adaptive'][:,h-1,cause],cs[ref][:,h-1,cause],t,h,cause,repeats=100)
                            intervals.append(dict(model=name,split=key,horizon=h,cause=cause,reference=ref,lo=lo,hi=hi))
    metrics=pd.concat(metrics,ignore_index=True).merge(pd.DataFrame(observed),on=['split','horizon','cause'])
    intervals=pd.DataFrame(intervals)
    print('METRICS\n'+metrics.to_csv(index=False,float_format='%.7f'),flush=True)
    print('CI_PAIRED_ADAPTIVE_MINUS_REF\n'+intervals.to_csv(index=False,float_format='%.7f'),flush=True)
    if len(sys.argv)>1:
        dest=Path(sys.argv[1])
        dest.mkdir(parents=True,exist_ok=False)
        metrics.to_csv(dest/'metrics.csv',index=False)
        plot_metrics(metrics,dest/'forecast_vs_observed.png')
        (dest/'README.md').write_text(README,encoding='utf-8')
        intervals.to_csv(dest/'paired_intervals.csv',index=False)
        (dest/'data_audit.json').write_text(json.dumps([x[1] for x in pairs],indent=2))
        (dest/'fit_summary.json').write_text(json.dumps(dict(fits=fit_info,adapters=adapter_info),indent=2))
        for name,model in models.items():
            path=dest/(name+'.pkl')
            model.save(path)
            restored=type(model).load(path)
            example=tests['2015_later_vintage'].iloc[:5]
            np.testing.assert_allclose(restored.predict_hazards(example), model.predict_hazards(example))
    print('PILOT_VERIFIED',flush=True)


README = """# Freddie Mac: первый пилот на реальных данных

Запуск из корня проекта (новый каталог отчёта должен отсутствовать):

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv312/bin/python -B reports/freddie-pilot-2026-12-10-verified/freddie_pilot.py reports/freddie-pilot-reproduction

Архивы sample_2010.zip–sample_2015.zip читаются без распаковки. [Словарь Freddie Mac](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf) определяет позиции полей, 90+ дней и код 01 (полная добровольная выплата или погашение в срок); в пилоте код 01 считается досрочным только при положительном остаточном сроке. Начальная когорта ограничена кредитами с подтверждённым текущим состоянием в возрасте 0 и непрерывным входом в первый платёжный месяц; тем самым выводы относятся к этой выборке, а не ко всем кредитам. В локальных 31-колоночных файлах флаг Relief Refinance находится в колонке 28, а не 29, как в текущей общей схеме; проверены допустимые значения флага и связь с LTV выше 105. Признаки фиксируются на старте: FICO, исходный LTV (включая допустимые значения HARP), ставка, возраст; идентификатор не является признаком. Неопределённые истории цензурируются по правилам существующего прототипа.

Регрессия и MLP: выдачи 2010–2011; валидация 2012–2013. Использованные месячные исходы заканчиваются в ноябре 2013. Адаптация: непересекающаяся часть 2014, максимум 6 месяцев на кредит, данные до ноября 2014. Остаток 2014: ретроспективный тест той же годовой когорты. 2015: отдельный перенос на более позднюю когорту. Параметры адаптации пилотные, не подбирались по тесту. Сравнение на 12/24/36: Brier с весами цензурирования, времязависимый AUC, средний прогноз и оценка Aalen–Johansen. Интервалы в paired_intervals.csv условны на обученных моделях и фиксированной выборке адаптации: bootstrap только тестовых кредитов, не когорты или всего процесса обучения.

baseline.pkl и mlp.pkl — локальные доверенные артефакты, не загружайте чужие pickle. Поправки к логитам и число событий доступны в fit_summary.json. Это технический пилот, не итоговая оценка научной гипотезы и не инструмент кредитного решения.
"""

def plot_metrics(metrics,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    subset=metrics.loc[metrics['split'].eq('2015_later_vintage')]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.4),layout='constrained')
    styles=[('baseline','base','Регрессия','#e67436','-'),
            ('mlp','base','MLP','#176a83','-'),
            ('mlp','adaptive','MLP + адаптация','#734090','--')]
    for ax,cause,title in zip(axes,(1,2),('Дефолт 90+ дней','Полное досрочное погашение')):
        group=subset.loc[subset.cause.eq(cause)]
        obs=group.drop_duplicates('horizon').sort_values('horizon')
        ax.plot(obs.horizon,obs.observed,'o-',label='Наблюдаемая доля (AJ)',color='#222222',lw=2.2)
        for model,variant,label,col,line in styles:
            p=group.loc[group.model.eq(model)&group.variant.eq(variant)].sort_values('horizon')
            ax.plot(p.horizon,p.mean_predicted,marker='o',label=label,c=col,ls=line,lw=1.6)
        ax.set(title=title,xlabel='Месяцы от начала прогноза',xticks=[12,24,36],ylim=(0,None))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    axes[1].legend(loc='upper left',frameon=False,fontsize=8)
    fig.suptitle('Когорта 2015 • прогноз и наблюдаемая накопленная частота',fontweight='bold')
    fig.savefig(path,dpi=130)
    plt.close(fig)

if __name__=='__main__': main()
