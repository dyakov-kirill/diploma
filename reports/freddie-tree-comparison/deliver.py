from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).parent
out=root/'summary';out.mkdir(exist_ok=True)
obj=json.loads((root/'result.json').read_text())
w=obj['windows'];lab={'all':'Фев–окт','h1':'Фев–июн','h2':'Июл–окт'}
name={'mlp':'Нейросеть','boost':'Бустинг','logit':'Логит'}
colors={'mlp':'#858e9f','boost':'#007d91','logit':'#c37a27','actual':'#281b42'}
x=np.arange(3)
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.6),layout='constrained',gridspec_kw={'width_ratios':[1.125,1]})
for j,k in enumerate(('actual','mlp','boost','logit')):
    vals=[r['metrics']['mlp']['2']['observed'] if k=='actual' else r['metrics'][k]['2']['predicted'] for r in w.values()]
    a.bar(x+(j-1.5)*.19,vals,width=.17,label='Факт' if k=='actual' else name[k],color=colors[k])
a.set(xticks=x,xticklabels=list(lab.values()),title='Досрочное погашение к 6 месяцам',ylim=(0,max(.055,max(t['predicted'] for p in w.values() for t in (m['2'] for m in p['metrics'].values()))*1.18)))
a.yaxis.set_major_formatter(PercentFormatter(1));a.grid(axis='y',alpha=.2);a.legend(frameon=False,fontsize=8,ncol=4,loc='upper center')
for y,key in enumerate(reversed(lab)):
    for j,k in enumerate(('boost','logit')):
        c=w[key]['compare'][k]['brier2'];d,l,h=[c[t]*1000 for t in ('delta','lo','hi')]
        b.errorbar(d,y+.24*(.5-j),xerr=[[d-l],[h-d]],fmt='o',color=colors[k],capsize=4,lw=1.5)
b.axvline(0,color='#9c3449',ls='--',lw=1)
b.set(yticks=[0,1,2],yticklabels=list(reversed(lab.values())),ylim=(-.45,2.4),title='Изменение Brier относительно нейросети',
      xlabel='Δ Brier × 1 000; левее — лучше')
b.grid(axis='x',alpha=.2)
fig.suptitle('Одинаковые кредиты и признаки, разные алгоритмы',fontsize=15,weight='bold')
fig.savefig(out/'alternatives.png',dpi=180);plt.close(fig)

m=w['all']['metrics'];pt=obj['passes'];c=obj['configuration']
fmt=lambda x:f'{x:.3%}'
labelpass=lambda x:'пройден' if x else 'не пройден'
lines=['# Бустинг и логит против базовой нейросети','',
       f"**Критерий улучшения: бустинг — {labelpass(pt['boost'])}; логит — {labelpass(pt['logit'])}.**",'',
       f"Повторная временная оценка: {w['all']['n']:,} кредитов, февраль–октябрь 2025, прогноз на 6 месяцев. Нейросеть, бустинг и логит: одна выборка, признаки и определение исходов.",
       '', '| Исход | Метрика | Нейросеть | Бустинг | Логит |', '|---|---|---:|---:|---:|']
for cause,desc in (('2','Досрочное погашение'),('1','Просрочка 90+ дней')):
    for metric,word,formatter in (('predicted',f"Средний прогноз (факт {fmt(m['mlp'][cause]['observed'])})",fmt),
                                  ('brier','Brier ↓',lambda x:f'{x:.6f}'),('auc','AUC ↑',lambda x:f'{x:.3f}')):
        vals=' | '.join(formatter(m[k][cause][metric]) for k in ('mlp','boost','logit'))
        lines.append(f'| {desc} | {word} | {vals} |')
lines+=['','Δ Brier погашения (относительно MLP), 95% интервалы:']
for key,label in lab.items():
    line=[]
    for k in ('boost','logit'):
        d=w[key]['compare'][k]['brier2']
        line.append(f"{name[k]} {d['delta']:+.7f} [{d['lo']:+.7f}; {d['hi']:+.7f}]")
    lines.append(f"- {label}: {'; '.join(line)}.")
lines+=['',f"Валидация выбрала для бустинга до {c['boost_chosen'][0]} листьев и {c['boost_chosen'][1]} итераций; для логита C={c['logit_chosen']}. Гиперпараметры не выбирались на 2025.",
        '', 'Вместо классификации итогового статуса без учёта времени все три алгоритма предсказывают условные вероятности исходов в каждом месяце. Накопленные вероятности построены с учётом конкуренции исходов. Бустинг не является Random Survival Forest.',
        '', '**Ограничения.** Когорты 2025 уже использовались для диагностики, это не независимый тест. Парные интервалы условны на фиксированных моделях и когорте. В тесте всего 36 случаев просрочки 90+.',
        '', '## Как повторить', '', 'В проекте нужны исходные sample_2021.zip–sample_2025.zip в Downloads, а также существующие папки freddie-refinance-spread и freddie-rank-calibration. Из папки эксперимента (freeze требует отсутствия папки frozen):',
        '', '```bash','export PYTHONPATH=../../src','../../.venv312/bin/python -m unittest -v test_alternatives','../../.venv312/bin/python study.py freeze','../../.venv312/bin/python study.py score','../../.venv312/bin/python deliver.py','```']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
pd.DataFrame([dict(period=period,model=k,cause=c,n=a['n'],**v) for period,a in w.items()
              for k,by_c in a['metrics'].items() for c,v in by_c.items()]).to_csv(out/'metrics.csv',index=False)
pd.DataFrame([dict(period=period,model=k,stat=s,**v) for period,a in w.items() for k,by_s in a['compare'].items()
              for s,v in by_s.items()]).to_csv(out/'comparisons.csv',index=False)
files=[(out/n,n) for n in ('RESULTS.md','alternatives.png','metrics.csv','comparisons.csv')]
files += [(root/n,n) for n in ('PROTOCOL.md','result.json','alternatives.py','test_alternatives.py','study.py','deliver.py')]
arc=out/'diploma-alternative-models.zip'
with ZipFile(arc,'w',ZIP_DEFLATED) as z:
    for source,n in files:z.write(source,n)
with ZipFile(arc) as z:assert len(z.namelist())==10 and z.testzip() is None
assert (out/'alternatives.png').stat().st_size>10000
print((out/'RESULTS.md').read_text())
