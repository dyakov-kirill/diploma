from pathlib import Path
import json
import zipfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).parent
doc=json.loads((root/'evaluation.json').read_text())
fit=json.loads((root/'frozen'/'receipt.json').read_text())
wins=doc['windows']
monthly=pd.DataFrame(doc['monthly'])
out=root/'summary';out.mkdir(exist_ok=True)
summary=[]
for window,w in wins.items():
    for method,s in w['metrics'].items():
        for cause,a in s.items():
            summary.append(dict(window=window,n=w['n'],cause=cause,model=method,**a))
pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False)
pd.DataFrame([dict(window=name,contrast=k,**c) for name,w in wins.items() for k,c in w['comparison'].items()]).to_csv(out/'comparisons.csv',index=False)
fig,(a,b)=plt.subplots(1,2,figsize=(11.8,4.4),layout='constrained',gridspec_kw={'width_ratios':[1.45,1]})
xs=np.arange(len(monthly))
a.plot(xs,monthly.observed,'o-',label='Наблюдалось',color='#231942',lw=1.6)
a.plot(xs,monthly.base,'s--',label='Без спреда',color='#6C7586',lw=1.4)
a.plot(xs,monthly.spread_prediction,'^-',label='Со спредом',color='#007D91',lw=1.6)
a.set(xticks=xs,xticklabels=monthly.month.str[-2:],xlabel='Месяц начала наблюдения в 2025',title='Досрочное погашение к 6 месяцам',ylim=(0,None))
a.annotate('30 кредитов', xy=(0, 0), xytext=(12, 12), textcoords='offset points', fontsize=8, color='#231942');a.yaxis.set_major_formatter(PercentFormatter(1));a.grid(axis='y',alpha=.21);a.legend(frameon=False,fontsize=9)
for i,(k,label) in enumerate((('2025','Фев–окт'),('2025-H1','Фев–июн'),('2025-H2','Июл–окт'))):
    v=wins[k]['comparison']['brier2']
    delta,lo,hi=(v[x]*1000 for x in ('delta','lo','hi'))
    b.errorbar(delta,2-i,xerr=[[delta-lo],[hi-delta]],fmt='o',color='#007D91',capsize=4,lw=1.6)
b.axvline(0,color='#9C3449',ls='--',lw=1)
b.set(yticks=[2,1,0],yticklabels=['Фев–окт','Фев–июн','Июл–окт'],ylim=(-.45,2.45),
      title='Изменение Brier со спредом',xlabel='Δ Brier × 1 000; левее — лучше')
b.grid(axis='x',alpha=.21)
fig.suptitle('Признак рефинансирования • повторная проверка',fontsize=15,weight='bold')
fig.savefig(out/'refinance-spread.png',dpi=180);plt.close(fig)

m=wins['2025']['metrics'];cmp=wins['2025']['comparison'];p=m['base']['2'];q=m['spread']['2'];d=m['base']['1'];e=m['spread']['1']
def fmt(x):return f'{x:.3%}'
def ci(c):return f"{c['delta']:+.8f} [{c['lo']:+.8f}; {c['hi']:+.8f}]"
n=wins['2025']['n']
wline='прошёл' if doc['meets_diagnostic'] else 'не прошёл'
lines=[
    '# Ставка рынка и досрочное погашение',
    '',
    f'**Признак {wline} проверку по заранее заданному критерию.** Горизонт — 6 месяцев; {n:,} кредитов с началом наблюдения в феврале–октябре 2025 (в феврале 30 кредитов), {q["events"]:,} досрочных погашений, {e["events"]} случаев просрочки 90+ дней.',
    '',
    '| Метрика | Без спреда | Со спредом |',
    '|---|---:|---:|',
    f"| Погашение: средний прогноз (факт {fmt(q['observed'])}) | {fmt(p['predicted'])} | {fmt(q['predicted'])} |",
    f"| Погашение: IPCW Brier ↓ | {p['brier']:.6f} | {q['brier']:.6f} |",
    f"| Погашение: AUC ↑ | {p['auc']:.3f} | {q['auc']:.3f} |",
    f"| Просрочка 90+ дней: средний прогноз (факт {fmt(e['observed'])}) | {fmt(d['predicted'])} | {fmt(e['predicted'])} |",
    f"| Просрочка 90+ дней: IPCW Brier ↓ | {d['brier']:.6f} | {e['brier']:.6f} |",
    f"| Просрочка 90+ дней: AUC ↑ | {d['auc']:.3f} | {e['auc']:.3f} |",
    '',
    'Δ Brier погашения (со спредом минус контроль), парный 95% интервал:',
    *[f"- {k}: {ci(w['comparison']['brier2'])}." for k,w in wins.items()],
    f"- Δ Brier просрочки на 2025: {ci(cmp['brier1'])}.",
    '',
    f"Обучение: {fit['train']['n']:,} кредитов; валидация: {fit['val']['n']:,}. Три парных инициализации; использовано среднее прогнозов каждого ансамбля. Предыдущая замороженная MLP показана в CSV только для справки: отличие от неё включает изменение обучения, не только признак.",
    '',
    '**Ограничения.** Когорты 2025 уже изучались; результат не заменяет проверку на новом временном окне. Интервалы показывают неопределённость внутри этой выборки, а не между рыночными режимами. Полное досрочное погашение включает другие причины, помимо рефинансирования. Исследование не оценивает причинный эффект рыночной ставки.',
    '',
    'Источник ставок: [Freddie Mac PMMS](https://www.freddiemac.com/pmms) через [FRED MORTGAGE30US](https://fred.stlouisfed.org/series/MORTGAGE30US). Ставка должна быть датирована как минимум за неделю до начала наблюдения; будущие ставки не используются. Методика, критерии и хронология — в PROTOCOL.md.',
    '',
    'Для повторения в проекте поместить файлы в reports/freddie-refinance-spread, скачанные sample_2021.zip–sample_2025.zip оставить в Downloads. Из папки эксперимента: скачать ряд командой ниже, затем выполнить тест, freeze и score. Freeze требует отсутствия папки frozen (используйте отдельную копию для нового прогона); протокол сверяет хеши перед score.',
    '```bash',
    "curl -fsSL 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US&cosd=2021-12-01&coed=2025-12-31' > pmms.csv",
    "export PYTHONPATH=../../src",
    '../../.venv312/bin/python -m unittest -v test_spread',
    '../../.venv312/bin/python experiment.py freeze',
    '../../.venv312/bin/python experiment.py score',
    '../../.venv312/bin/python report.py',
    '```',
]
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
files=[(out/x,x) for x in ('RESULTS.md','metrics.csv','comparisons.csv','refinance-spread.png')]
files += [(root/x,x) for x in ('PROTOCOL.md','spread.py','experiment.py','test_spread.py','report.py')]
with zipfile.ZipFile(out/'diploma-refinance-spread.zip','w',zipfile.ZIP_DEFLATED) as z:
    for source,name in files: z.write(source,arcname=name)
with zipfile.ZipFile(out/'diploma-refinance-spread.zip') as z:
    assert z.testzip() is None and len(z.namelist())==9
assert len(summary)==18 and monthly.n.sum()==n and monthly.month.is_unique and monthly.month.is_monotonic_increasing and (out/'refinance-spread.png').stat().st_size>10000
print((out/'RESULTS.md').read_text())
