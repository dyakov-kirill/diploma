"""Loan-disjoint temporal experiment for Freddie Mac."""
from pathlib import Path
import argparse, itertools, json, time
import numpy as np
import pandas as pd
from credit_scenarios.adaptation import fit_adapter
from credit_scenarios.metrics import CensoringKM, aj_incidence, brier_score, calibration_table, evaluate, paired_brier_interval
from credit_scenarios.models.baseline import BaselineModel
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.splits import asof, split_ids

WINDOWS=(3,6,12)
HORIZONS=(12,24,36)
TARGETS=(2014,2015)
PENALTIES=(0.00005,0.0005,0.005,0.05,0.1)
STRENGTHS=(2,10,30)

def windowed(frame, months, date):
    x=asof(frame,date)
    late=x.duration.gt(months)
    x.loc[late,'event']=0
    x.loc[late,'duration']=months
    return x

def cohort(frame, year):
    return frame.loc[frame.vintage.eq(year)&pd.to_datetime(frame.prediction_date).dt.year.eq(year)].copy()

def partition(frame, seed):
    a,b=split_ids(frame.loan_id,seed=seed)
    assert set(a).isdisjoint(b) and len(a)+len(b)==len(frame)
    return frame.loc[frame.loan_id.isin(a)].copy(),frame.loc[frame.loan_id.isin(b)].copy()

def constant_curves(train,horizon,n):
    d=train.duration.to_numpy(int); e=train.event.to_numpy(int)
    s=1.; mass=np.zeros(2); curve=[]
    for month in range(1,horizon+1):
        risk=np.count_nonzero(d>=month)
        assert risk>0, 'training support inadequate'
        occur=np.array([np.count_nonzero((d==month)&(e==k)) for k in (1,2)])/risk
        mass+=s*occur; s*=1-occur.sum()
        curve.append([s,*mass])
    return np.repeat(np.array(curve)[None,:,:],n,axis=0)

class FrozenHazards:
    def __init__(self,frame,raw):
        self.ids=frame.loan_id.tolist(); self.raw=raw
    def predict_hazards(self,frame,months):
        assert self.ids==frame.loan_id.tolist() and self.raw.shape[1]>=months
        return self.raw[:,:months]

def fitted(frame,year):
    cutoff=f'{year-1}-11'
    previous=asof(frame.loc[frame.vintage.lt(year)],cutoff).sort_values(['prediction_date','loan_id'])
    stop=previous.prediction_date.iloc[int(.8*len(previous))]
    val=previous.loc[previous.prediction_date.ge(stop)]
    fit=previous.loc[previous.prediction_date.lt(stop)]
    if len(fit)>26000:
        fit=fit.sample(n=26000,random_state=42+year).sort_values('loan_id')
    assert set(fit.loan_id).isdisjoint(val.loan_id)
    print('TRAINING',year,len(fit),len(val),cutoff,dict(fit.event.value_counts()),flush=True)
    for name,obj,epochs in [('baseline',BaselineModel(),180),('mlp',MLPModel(),30)]:
        start=time.monotonic()
        model=obj.fit(fit,epochs=epochs,validation=val,**({'patience':6} if name=='mlp' else {}))
        print('FITTED',year,name,round(time.monotonic()-start,1),len(model.training_loss),model.max_month,flush=True)
        yield name,model,fit,val,cutoff

def prep_windows(model,cal,date):
    out={}
    for w in WINDOWS:
        sample=windowed(cal,w,date)
        out[w]=(sample,FrozenHazards(sample,model.predict_hazards(sample,w)))
    return out

def tune(frame,dest):
    freeze='2013-11'
    cal,hidden=partition(cohort(frame,2012),2012)
    truth=windowed(hidden,12,freeze)
    km=CensoringKM.fit(truth.duration,truth.event)
    rows=[]; chosen={}
    for name,model,a,b,cut in fitted(frame,2012):
        assert model.max_month>=12
        assert set(a.loan_id).isdisjoint(set(cal.loan_id)|set(truth.loan_id))
        raw=model.predict_hazards(truth,12)
        plain=hazards_to_curves(raw)
        def score(curves,k):
            return brier_score(curves[:,11,k],truth.duration,truth.event,12,k,km)
        denominators={k:max(score(plain,k),1e-6) for k in (1,2)}
        for w,(sample,frozen) in prep_windows(model,cal,freeze).items():
            settings=itertools.chain((('fixed',p,0) for p in PENALTIES),
                                     (('adaptive',p,s) for p in PENALTIES for s in STRENGTHS))
            for variant,penalty,strength in settings:
                adapter=fit_adapter(frozen,sample,adaptive=variant=='adaptive',regularization=penalty,strength=strength)
                curves=hazards_to_curves(adapter.transform(raw))
                scores={k:score(curves,k) for k in (1,2)}
                total=np.mean([scores[k]/denominators[k] for k in (1,2)])
                rows.append(dict(model=name,variant=variant,window=w,penalty=penalty,strength=strength,
                                 objective=float(total),default_brier=scores[1],prepay_brier=scores[2],
                                 cal_default=int(adapter.counts[0]),cal_prepay=int(adapter.counts[1])))
        f=pd.DataFrame(rows)
        rank=f.loc[f.model.eq(name)].groupby(['variant','penalty','strength'],as_index=False).objective.mean()
        for v in ('fixed','adaptive'):
            best=rank.loc[rank.variant.eq(v)].sort_values(['objective','penalty','strength'],ascending=[True,False,True]).iloc[0]
            chosen[(name,v)]=(float(best.penalty),float(best.strength))
    pd.DataFrame(rows).to_csv(dest/'historical_tuning.csv',index=False)
    (dest/'chosen_settings.json').write_text(json.dumps({f'{k[0]}_{k[1]}':v for k,v in chosen.items()},indent=2))
    print('CHOSEN',chosen,flush=True)
    return chosen

def add_metrics(rows, bins, curves, truth, year, model, method, w, counts):
    assert np.isfinite(curves).all() and np.allclose(curves.sum(axis=2),1,atol=1e-6)
    assert (np.diff(curves[:,:,1:],axis=1)>=-1e-12).all()
    for q in evaluate(curves,truth).itertuples():
        p=curves[:,q.horizon-1,q.cause]
        marker=dict(vintage=year,model=model,method=method,window=w,horizon=q.horizon,cause=q.cause)
        rows.append(dict(**marker,n=len(truth),brier=q.brier,auc=q.auc,status=q.status,
                         observed_events=int((truth.event.eq(q.cause)&truth.duration.le(q.horizon)).sum()),
                         predicted=float(p.mean()),observed=aj_incidence(truth.duration,truth.event,q.horizon,q.cause),
                         cal_default=counts[0],cal_prepay=counts[1]))
        if q.horizon==36 and model!='constant':
            stats=calibration_table(p,truth.duration,truth.event,q.horizon,q.cause)
            for record in stats.to_dict('records'): bins.append(dict(**marker,**record))

def trial(frame,year,chosen,dest,repeats):
    cal,truth=partition(cohort(frame,year),year)
    windows_date=f'{year+1}-11'
    nrows=[]; bins=[]; effects=[]; logs=[]
    for name,model,train,val,cut in fitted(frame,year):
        assert model.max_month>=36 and set(train.loan_id).isdisjoint(set(cal.loan_id)|set(truth.loan_id))
        assert set(val.loan_id).isdisjoint(set(cal.loan_id)|set(truth.loan_id))
        if name=='baseline':
            const=constant_curves(pd.concat([train,val]),36,len(truth))
            add_metrics(nrows,bins,const,truth,year,'constant','base',0,(0,0))
        raw=model.predict_hazards(truth,36); plain=hazards_to_curves(raw)
        add_metrics(nrows,bins,plain,truth,year,name,'base',0,(0,0))
        for w,(sample,frozen) in prep_windows(model,cal,windows_date).items():
            compare={'base':plain}
            for variant in ('fixed','adaptive'):
                p,s=chosen[(name,variant)]
                ad=fit_adapter(frozen,sample,adaptive=variant=='adaptive',regularization=p,strength=s)
                counts=tuple(map(int,ad.counts))
                curves=hazards_to_curves(ad.transform(raw)); compare[variant]=curves
                logs.append(dict(vintage=year,model=name,method=variant,window=w,adapt_n=len(sample),
                                 base_cutoff=cut,adapt_cutoff=windows_date,train_n=len(train),val_n=len(val),
                                 duration_max=int(sample.duration.max()),counts=counts,delta=ad.delta.tolist(),
                                 status=ad.status,penalty=p,strength=s))
                add_metrics(nrows,bins,curves,truth,year,name,variant,w,counts)
            km=CensoringKM.fit(truth.duration,truth.event)
            for c in (1,2):
                for v,ref in [('adaptive','base'),('fixed','base'),('adaptive','fixed')]:
                    x=compare[v][:,35,c]; y=compare[ref][:,35,c]
                    def score(p): return brier_score(p,truth.duration,truth.event,36,c,km)
                    lo,hi=paired_brier_interval(x,y,truth,36,c,repeats=repeats,seed=year+w+c)
                    effects.append(dict(vintage=year,model=name,window=w,cause=c,n=len(truth),method=v,
                                        reference=ref,delta=score(x)-score(y),lo=lo,hi=hi))
            print('WINDOW_OK',year,name,w,len(sample),counts,'test',len(truth),flush=True)
        path=dest/f'{name}_{year}.pkl'
        model.save(path)
        restored=type(model).load(path)
        np.testing.assert_allclose(restored.predict_hazards(truth.iloc[:4]),model.predict_hazards(truth.iloc[:4]))
    chunks=[pd.DataFrame(z) for z in (nrows,bins,effects)]
    for name,table in zip(('metrics','calibration','effects'),chunks): table.to_csv(dest/f'{name}_{year}.csv',index=False)
    (dest/f'adapters_{year}.json').write_text(json.dumps(logs,indent=2))
    return chunks

def plots(effects,metrics,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    d=effects.loc[effects.reference.eq('base')]
    styles={'fixed':('o','#397f9a',-.16,'Постоянный штраф'),
            'adaptive':('D','#a74358',.16,'Адаптивный штраф')}
    for k,c in enumerate((1,2)):
        for j,model in enumerate(('baseline','mlp')):
            ax=axes[k,j]; panel=d.loc[d.model.eq(model)&d.cause.eq(c)]
            ax.axhline(0,color='#282828',lw=.8,ls=':')
            for row in panel.itertuples():
                pos=WINDOWS.index(row.window)+4*TARGETS.index(row.vintage)
                shape,color,offset,label=styles[row.method]
                ax.errorbar(pos+offset,row.delta,yerr=[[max(row.delta-row.lo,0)],[max(row.hi-row.delta,0)]],
                            capsize=3,fmt=shape,ms=4.5,color=color,
                            label=label if row.vintage==2014 and row.window==3 and k==j==0 else None)
            ax.set(xticks=[0,1,2,4,5,6],xticklabels=['3','6','12']*2,
                   title=f'{"Регрессия" if j==0 else "MLP"} · {"дефолт 90+" if k==0 else "досрочное погашение"}',
                   ylabel='Δ Brier на 36 месяцах')
            ax.text(.25,-.22,'2014',transform=ax.transAxes,ha='center',fontsize=8)
            ax.text(.75,-.22,'2015',transform=ax.transAxes,ha='center',fontsize=8)
            ax.grid(axis='y',alpha=.15)
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('Адаптация против исходной модели • ниже нуля лучше',fontweight='bold')
    fig.supxlabel('Окно адаптации, месяцы • условные 95% интервалы')
    fig.savefig(dest/'adaptation_effects.png',dpi=145); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout='constrained')
    for ax,(year,c) in zip(axes.ravel(),itertools.product(TARGETS,(1,2))):
        a=metrics.loc[metrics.vintage.eq(year)&metrics.cause.eq(c)]
        obs=a.drop_duplicates('horizon').sort_values('horizon')
        ax.plot(obs.horizon,obs.observed,'o-',color='#222222',label='Частота (AJ)')
        for model,method,w,name,col,ls in [('constant','base',0,'Историческая частота','#69717b',':'),
                ('baseline','base',0,'Регрессия','#e67436','-'),('mlp','base',0,'MLP','#176a83','-'),
                ('mlp','adaptive',12,'MLP + адаптация 12 мес.','#734090','--')]:
            t=a.loc[a.model.eq(model)&a.method.eq(method)&a.window.eq(w)].sort_values('horizon')
            ax.plot(t.horizon,t.predicted,'o',ls=ls,label=name,c=col,ms=3)
        ax.set(title=f'{year} · {"дефолт 90+" if c==1 else "досрочное погашение"}',
               xlabel='Горизонт, мес.',xticks=HORIZONS,ylim=(0,None))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y',alpha=.15)
    axes[0,1].legend(frameon=False,fontsize=7)
    fig.suptitle('Накопленные вероятности: прогноз и фактическая частота',fontweight='bold')
    fig.savefig(dest/'forecast_by_cohort.png',dpi=145); plt.close(fig)

def markdown(effects,metrics,dest):
    m=metrics.loc[metrics.horizon.eq(36)&metrics.model.eq('mlp')&
        ((metrics.method.eq('base')) | (metrics.method.eq('adaptive')&metrics.window.eq(12)))].copy()
    lines=['# Кредитный скоринг: проверка адаптации на отложенных когортах','',
           '## Протокол',
           'Сценарии: первое достижение 90+ дней просрочки и полное досрочное погашение. Накопленные риски сравниваются через 12, 24 и 36 месяцев.',
           'Окна 3, 6 и 12 месяцев. Штрафы выбраны по 12-месячному Brier на когорте 2012 (доступные исходы до ноября 2013); две причины имеют одинаковый вес после нормировки на исходную модель.',
           'На 2014 и 2015 сравниваются непересекающиеся кредиты одного года. Это ретроспективное уточнение риска когорты на независимых кредитах, не проверка прогноза в режиме реального времени.',
           'Контрольный прогноз — кривые без учёта признаков из более ранних кредитов (Aalen–Johansen). Метрики: IPCW Brier, времязависимый AUC и доли событий. Интервалы отражают разброс на тестовых кредитах при фиксированном обучении, не неопределённость между эпохами.',
           '', '## На 36 месяцах: MLP','',
           '| Когорта | Исход | Наблюдалось | Без адаптации | Адаптация, 12 мес. |','|---|---|---:|---:|---:|']
    for (year,c),part in m.groupby(['vintage','cause']):
        a=part.set_index('method')
        lines.append(f"| {year} | {'Дефолт 90+' if c==1 else 'Досрочное погашение'} | {a.loc['base','observed']:.2%} | {a.loc['base','predicted']:.2%} | {a.loc['adaptive','predicted']:.2%} |")
    lines += ['', '## Как читать эффект', 'Отрицательное Δ Brier лучше. Смотрите отдельно каждый исход, модель, окно и когорту. effects.csv содержит и сравнение с постоянным штрафом. Не усредняйте причины без определения весов. Это исследование, а не инструмент решения по заявке.', '',
              '## Файлы', '- metrics.csv — все метрики; calibration.csv — калибровочные группы; effects.csv — парные разности и интервалы.', '- historical_tuning.csv, chosen_settings.json, adapters_*.json — параметры, история выбора и счётчики событий.', '- adaptation_effects.png, forecast_by_cohort.png — графики. *_201[45].pkl — локальные веса; не открывайте чужие pickle.', '',
              '## Повтор запуска', 'Из корня проекта в виртуальном окружении .venv312:', '',
              '    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv312/bin/python -B reports/freddie-rolling-2026-12-10/prepare.py',
              '    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv312/bin/python -B reports/freddie-rolling-2026-12-10/rolling_study.py --output reports/freddie-rolling-replay']
    (dest/'STUDY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--repeats',type=int,default=120)
    ns=parser.parse_args()
    home=Path(__file__).resolve().parent
    dest=ns.output or home/'results'
    if ns.repeats<50: raise ValueError('at least 50 bootstrap repetitions')
    dest.mkdir(parents=True,exist_ok=False)
    frames=[pd.read_csv(home/'local_cache'/f'canonical_{y}.csv.gz',parse_dates=['prediction_date']) for y in range(2010,2016)]
    frame=pd.concat(frames,ignore_index=True)
    assert frame.loan_id.is_unique and frame.event.isin([0,1,2]).all()
    (dest/'cohort_audit.json').write_text(json.dumps([json.loads((home/'local_cache'/f'audit_{y}.json').read_text()) for y in range(2010,2016)],indent=2))
    print('STUDY_INPUTS',len(frame),flush=True)
    chosen=tune(frame,dest)
    trials=[trial(frame,y,chosen,dest,ns.repeats) for y in TARGETS]
    metrics,bins,effects=[pd.concat([x[i] for x in trials],ignore_index=True) for i in range(3)]
    for name,table in [('metrics',metrics),('calibration',bins),('effects',effects)]: table.to_csv(dest/f'{name}.csv',index=False)
    assert len(metrics)==180 and len(effects)==72 and metrics.brier.notna().all()
    assert effects[['delta','lo','hi']].notna().all().all()
    plots(effects,metrics,dest); markdown(effects,metrics,dest)
    print('STUDY_OK',dest,flush=True)

if __name__=='__main__': main()
