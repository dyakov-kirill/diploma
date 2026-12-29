from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).parent
data=json.loads((root/'result.json').read_text())
out=root/'summary';out.mkdir(exist_ok=True)
chart=out/'online-prepayment.png'
m=data['months'];x=np.arange(len(m))
fig,(a,b)=plt.subplots(1,2,figsize=(11.8,4.7),layout='constrained',gridspec_kw={'width_ratios':[1.45,1]})
colors=('black','#78808c','#ca7a26','#007d91')
for j,(key,label) in enumerate((('observed','Факт'),('frozen','Без обновления'),('mature_only','Зрелые когорты'),('partial_included','Все доступные отчёты'))):
    p=[v[key] if j<2 else v[key]['predicted'] for v in m]
    a.plot(x,p,marker='o',ms=4,color=colors[j],label=label,ls='--' if j==1 else '-',lw=1.6)
a.set(xticks=x,xticklabels=[f"{v['month'][-2:]}*" if v['n']<50 else v['month'][-2:] for v in m],ylim=(0,None),xlabel='Месяц начала наблюдения в 2025',title='Досрочное погашение к 6 месяцам')
a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(frameon=False,fontsize=8,ncol=2);a.grid(axis='y',alpha=.21)
for j,(key,label) in enumerate((('all','Фев–окт'),('h1','Фев–июн'),('h2','Июл–окт'))):
    for k,meth in enumerate(('mature_only','partial_included')):
        q=data['periods'][key]['comparisons'][meth]['brier2']
        mean,lo,hi=[q[v]*1000 for v in ('delta','lo','hi')]
        b.errorbar(mean,2-j+(.12 if k==0 else -.12),xerr=[[mean-lo],[hi-mean]],fmt='o',capsize=3,color=colors[2+k])
b.axvline(0,color='#9c3449',ls='--',lw=1)
b.set(yticks=[2,1,0],yticklabels=['Фев–окт','Фев–июн','Июл–окт'],ylim=(-.45,2.45),xlabel='Δ Brier × 1 000; левее — лучше',title='Изменение ошибки относительно контроля')
b.grid(axis='x',alpha=.21)
fig.suptitle('Обновление прогноза по недавним погашениям',fontsize=15,weight='bold')
fig.supxlabel('* В феврале всего 30 кредитов. Интервалы 95% условны на фиксированных прогнозах.',fontsize=9)
fig.savefig(chart,dpi=175);plt.close(fig)

p=data['periods'];w=p['all']
labels={'frozen':'Без обновления','mature_only':'Только зрелые когорты','partial_included':'Все доступные отчёты'}
fmt=lambda x:f'{x:.3%}'
lines=['# Помесячное обновление прогноза полного досрочного погашения','',
       '**Критерий улучшения пройден.**' if data['passes_diagnostic'] else '**Критерий улучшения не пройден.**','',
       f"В ретроспективе {w['n']:,} кредитов с началом наблюдения в феврале–октябре 2025 г. Горизонт — 6 месяцев. Фактическая оценка досрочного погашения Aalen–Johansen: **{fmt(w['metrics']['frozen']['2']['observed'])}**.",
       '', '| Модель | Средний прогноз | Brier ↓ | AUC ↑ |', '|---|---:|---:|---:|']
for k,label in labels.items():
    a=w['metrics'][k]['2']
    lines.append(f"| {label} | {fmt(a['predicted'])} | {a['brier']:.6f} | {a['auc']:.3f} |")
lines.extend(['','Основной вариант (все доступные отчёты) против контроля:'])
for k,label in (('all','Февраль–октябрь'),('h1','Февраль–июнь'),('h2','Июль–октябрь')):
    a=p[k]['comparisons']['partial_included']['brier2']
    lines.append(f"- {label}: Δ Brier {a['delta']:+.6f}; 95% интервал [{a['lo']:+.6f}; {a['hi']:+.6f}].")
a=w['metrics']['partial_included']['1']
lines.extend(['',f"Вероятности просрочки 90+ дней неизменны для каждого кредита и каждого горизонта от 1 до 6 месяцев по построению (проверено точное совпадение на 6 месяцах). Их среднее осталось {fmt(a['predicted'])} при факте {fmt(a['observed'])}. Это не исправление калибровки самой просрочки.",
    '', 'На каждый месяц обновление видит только отчёты не позднее M−2. Уже произошедшие погашения из более ранних когорт учитываются, а будущие для этих же кредитов считаются неизвестными. Веса сети, время прогноза и правило работы с редкими событиями не подбирались по результатам этой проверки.',
    '', 'Это повторная временная проверка, не независимый тест: когорты уже использовались в исследовании. Интервалы условны на фиксированной последовательности прогнозов и не оценивают устойчивость к смене рыночного режима. Нужна проверка на следующем выпуске данных.',
    '', '## Как повторить', '', 'В проекте нужны исходные архивы sample_2024.zip и sample_2025.zip в Downloads, а также существующие папки отчетов freddie-refinance-spread и freddie-rank-calibration. Из папки этого эксперимента:', '',
    '```bash', 'export PYTHONPATH=../../src', '../../.venv312/bin/python -m unittest -v test_online',
    '../../.venv312/bin/python replay.py', '../../.venv312/bin/python deliver.py','```'])
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
flat=[]
for row in m:
    v={k:x for k,x in row.items() if not isinstance(x,dict)}
    for k in ('mature_only','partial_included'):
        v.update({f'{k}_{x}':y for x,y in row[k].items()})
    flat.append(v)
with open(out/'monthly.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
archive=out/'diploma-online-prepayment.zip'
with ZipFile(archive,'w',ZIP_DEFLATED) as z:
    for s in ('RESULTS.md','monthly.csv','online-prepayment.png'):z.write(out/s,s)
    for s in ('PROTOCOL.md','online.py','test_online.py','replay.py','deliver.py','result.json'):z.write(root/s,s)
with ZipFile(archive) as z: assert len(z.namelist())==9 and z.testzip() is None
assert sum(a['n'] for a in m)==w['n'] and chart.stat().st_size>10000
print((out/'RESULTS.md').read_text())
