from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).parent
out=root/'summary';out.mkdir(exist_ok=True)
data=json.loads((root/'result.json').read_text())
win=data['windows']
g=pd.DataFrame(data['groups'])
g['label']=g.group.map({'P':'Покупка','C':'Рефинансирование\nс получением средств',
                         'N':'Рефинансирование\nбез получения средств','R':'Прочее рефинансирование','9':'Неизвестно'})
g=g.sort_values('n',ascending=False).reset_index(drop=True)
g.drop(columns='label').to_csv(out/'purpose.csv',index=False)
pd.DataFrame([dict(period=period,n=w['n'],cause=c,model=k,**val) for period,w in win.items()
              for k,by_c in w['metrics'].items() for c,val in by_c.items()]).to_csv(out/'metrics.csv',index=False)
pd.DataFrame([dict(period=period,metric=metric,**val) for period,w in win.items()
              for metric,val in w['comparison'].items()]).to_csv(out/'comparisons.csv',index=False)
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.7),layout='constrained',gridspec_kw={'width_ratios':[1.45,1]})
x=np.arange(len(g))
for j,(k,label,color) in enumerate((('observed','Факт','#231942'),('base','Базовая','#9ca3af'),('candidate','Расширенная','#007d91'))):
    a.bar(x+(j-1)*.23,g[k],width=.21,label=label,color=color)
a.set(xticks=x,xticklabels=[f'{v.label}\nn={v.n:,}'.replace(',',' ') for v in g.itertuples()],
      title='Досрочное погашение к 6 месяцам',ylim=(0,max(g.observed.max(),g.candidate.max(),g.base.max())*1.25))
a.tick_params(axis='x',labelsize=8);a.legend(frameon=False,fontsize=9,ncol=3,loc='upper left')
a.grid(axis='y',alpha=.2);a.yaxis.set_major_formatter(PercentFormatter(1))
for y,key in enumerate(('h2','h1','all')):
    values=win[key]['comparison']['brier2']
    d,l,h=[values[k]*1000 for k in ('delta','lo','hi')]
    b.errorbar(d,y,xerr=[[d-l],[h-d]],fmt='o',color='#007d91',capsize=4,lw=1.6)
b.axvline(0,color='#9c3449',ls='--',lw=1)
b.set(yticks=[0,1,2],yticklabels=['Июл–окт','Фев–июн','Фев–окт'],ylim=(-.45,2.45),
      title='Изменение Brier при добавлении признаков',xlabel='Δ Brier × 1 000; левее — лучше')
b.grid(axis='x',alpha=.2)
fig.suptitle('Цель, срок и долговая нагрузка • повторная проверка',fontsize=15,weight='bold')
fig.savefig(out/'product-features.png',dpi=180);plt.close(fig)

m=win['all']['metrics']
fmt=lambda x:f'{x:.3%}'
ci=lambda d:f"{d['delta']:+.7f} [{d['lo']:+.7f}; {d['hi']:+.7f}]"
lines=['# Признаки кредита: цель выдачи, исходный срок и DTI','',
       '**Заранее заданный критерий улучшения пройден.**' if data['passes'] else '**Заранее заданный критерий улучшения не пройден.**','',
       f"Ретроспектива: {win['all']['n']:,} кредитов, начало наблюдения февраль–октябрь 2025, прогноз на 6 месяцев. Три парных инициализации; те же train и validation, что в базовой MLP. Без последующей общей поправки.",'',
       '| Исход | Метрика | Базовая | С новыми признаками |','|---|---|---:|---:|']
for c,name in (('2','Досрочное погашение'),('1','Просрочка 90+ дней')):
    a=m['base'][c];b=m['candidate'][c]
    lines += [f"| {name} | Средний прогноз (факт {fmt(a['observed'])}) | {fmt(a['predicted'])} | {fmt(b['predicted'])} |",
              f"| {name} | Brier ↓ | {a['brier']:.6f} | {b['brier']:.6f} |",
              f"| {name} | AUC ↑ | {a['auc']:.3f} | {b['auc']:.3f} |"]
lines+=['','Δ Brier погашения (расширенная минус базовая), с парным 95% интервалом:',
         *[f"- {label}: {ci(win[k]['comparison']['brier2'])}." for k,label in [('all','Фев–окт'),('h1','Фев–июн'),('h2','Июл–окт')]],
         f"- Δ Brier просрочки 90+, Фев–окт: {ci(win['all']['comparison']['brier1'])}.",
         '',f"Просрочек 90+: {m['base']['1']['events']}. Досрочных погашений: {m['base']['2']['events']}. Пропусков в тесте: DTI {data['missing']['dti']}, срок {data['missing']['term']}.",
         '', 'Новые поля взяты из сведений при выдаче. Справочник: [Freddie Mac SFLLD General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf). Цель выдачи — характеристика исходного кредита, не причина последующего полного погашения.',
         '', '**Ограничения.** Проверен пакет признаков, а не вклад каждого поля; подгруппы носят описательный характер. Когорты 2025 уже изучались. Интервалы условны на фиксированных моделях и когорте; для подтверждения нужен новый календарный период.',
         '', '## Как повторить', '', 'В проекте нужны исходные sample_2021.zip–sample_2025.zip в Downloads, а также папки freddie-refinance-spread и freddie-rank-calibration. Из папки этого эксперимента (freeze требует отсутствия папки frozen):', '',
         '```bash','export PYTHONPATH=../../src','../../.venv312/bin/python -m unittest -v test_products','../../.venv312/bin/python study.py freeze','../../.venv312/bin/python study.py score','../../.venv312/bin/python deliver.py','```']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
files=[(out/name,name) for name in ['RESULTS.md','purpose.csv','metrics.csv','comparisons.csv','product-features.png']]
files += [(root/name,name) for name in ['PROTOCOL.md','products.py','study.py','test_products.py','deliver.py','result.json']]
with ZipFile(out/'diploma-product-features.zip','w',ZIP_DEFLATED) as z:
    for source,name in files:z.write(source,name)
with ZipFile(out/'diploma-product-features.zip') as z:assert z.testzip() is None and len(z.namelist())==11
assert g.n.sum()==win['all']['n'] and (out/'product-features.png').stat().st_size>10000
print((out/'RESULTS.md').read_text())
