from pathlib import Path
import json
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
years=(2021,2022)
files=[root/f'eval_{y}' for y in years]
m=pd.concat([pd.read_csv(x/'metrics.csv') for x in files],ignore_index=True)
g=pd.concat([pd.read_csv(x/'groups.csv') for x in files],ignore_index=True)
p=pd.concat([pd.read_csv(x/'primary.csv') for x in files],ignore_index=True)
r={y:json.loads((root/f'eval_{y}'/'evaluation_receipt.json').read_text()) for y in years}
f={y:json.loads((root/f'frozen_{y}'/'receipt.json').read_text()) for y in years}
assert len(m)==36 and len(g)==180 and len(p)==4
assert set(m.status)=={'ok'} and p.select_dtypes('number').notna().all().all()
out=root/'summary';out.mkdir(exist_ok=False)
m.to_csv(out/'metrics.csv',index=False);g.to_csv(out/'risk_groups.csv',index=False);p.to_csv(out/'primary.csv',index=False)
(out/'receipts.json').write_text(json.dumps({y:dict(frozen=f[y],evaluation=r[y]) for y in years},ensure_ascii=False,indent=2))
names={1:'Просрочка 90+ дней',2:'Досрочное погашение'}
style={'raw':('#647387','Без поправки'),'rolling':('#266e86','Свежие доступные группы'),'mature':('#ad655c','Зрелая группа')}
fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
for ax,(y,c) in zip(axes.ravel(),[(2021,1),(2021,2),(2022,1),(2022,2)]):
    a=m.loc[m.year.eq(y)&m.cause.eq(c)]
    o=a.loc[a.method.eq('raw')].sort_values('horizon')
    ax.plot(o.horizon,o.observed,'o-',c='#242424',label='Наблюдалось (AJ)',lw=2)
    for k,(color,label) in style.items():
        b=a.loc[a.method.eq(k)].sort_values('horizon')
        ax.plot(b.horizon,b.predicted,'o--',c=color,label=label,ms=4)
    ax.set(title=f'{y} · {names[c]}',xlabel='Горизонт, мес.',xticks=[12,24,36],ylim=(0,None))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15)
axes[0,1].legend(frameon=False,fontsize=8)
fig.suptitle('Калибровка на новых когортах: прогноз против наблюдений',fontweight='bold')
fig.savefig(out/'calibration_holdouts.png',dpi=145);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10.8,4.2),layout='constrained')
for ax,y in zip(axes,years):
    a=g.loc[g.year.eq(y)&g.cause.eq(1)&g.horizon.eq(36)]
    t=a.loc[a.method.eq('raw')].sort_values('group')
    ax.plot(t.group,t.observed,'o-',c='#242424',label='Наблюдалось (AJ)',lw=2)
    for k in ('raw','rolling'):
        color,label=style[k];b=a.loc[a.method.eq(k)].sort_values('group')
        ax.plot(b.group,b.predicted,'o--',c=color,label=label,ms=4)
    ax.set(title=str(y),xlabel='Группа исходного риска (1 — низкая, 5 — высокая)',xticks=[1,2,3,4,5],ylim=(0,None))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15)
axes[1].legend(frameon=False,fontsize=8)
fig.suptitle('Просрочка 90+ на 36 месяцах по группам риска',fontweight='bold')
fig.savefig(out/'calibration_risk_groups.png',dpi=145);plt.close(fig)

def pc(x):return f'{x:.2%}'.replace('.',',')
def fmt(x):return f'{x:+.6f}'.replace('.',',')
headline='Критерий подтверждён на обеих новых когортах.' if all(r[y]['meets_criteria'] for y in years) else 'Заранее заданный критерий не выполнен на обеих новых когортах.'
lines=['# Калибровка риска: дополнительный эксперимент','',headline,'',
  'Модель не переобучалась. Два смещения меняют месячные условные вероятности. Для каждого года поправка рассчитана до чтения тестового архива из ранее доступных наблюдений. Ниже основной вариант на самых свежих допустимых когортах для 12/24/36; вариант по одной зрелой когорте описательный.',
  '','## На горизонте 36 месяцев','',
  '| Когорта | Исход | Наблюдалось | Базовая модель | После поправки | Δ абсолютного разрыва | Δ Brier |',
  '|---|---|---:|---:|---:|---:|---:|']
for row in p.itertuples():
    a=m.loc[m.year.eq(row.year)&m.horizon.eq(36)&m.cause.eq(row.cause)].set_index('method')
    lines.append(f"| {row.year} | {names[row.cause]} | {pc(a.loc['raw','observed'])} | {pc(a.loc['raw','predicted'])} | {pc(a.loc['rolling','predicted'])} | {fmt(row.delta_gap*100)} п.п. | {fmt(row.delta_brier)} |")
lines+=['','## По заранее заданному критерию','']
for y in years:
    a=p.loc[p.year.eq(y)].set_index('cause')
    gap=a.loc[1]
    bb=a.loc[2]
    gap_out='разрыв по дефолту устойчиво сократился' if gap.gap_hi<0 else 'устойчивое сокращение разрыва по дефолту не показано'
    pre='ограничение по Brier погашения выполнено' if bb.delta_brier<=.001 else 'Brier погашения ухудшился больше допустимого'
    lines.append(f"- {y}, {r[y]['audit']['included_n']} кредитов: {gap_out}; {pre}. Интервал Δ разрыва по дефолту: {fmt(gap.gap_lo*100)} … {fmt(gap.gap_hi*100)} п.п.")
lines+=['','## Как использовать этот результат',
 'Не переносить единую поправку между годами без проверки. Знак и размер ошибки могут меняться при сдвиге когорты. Отсутствие общей победы — результат эксперимента, а не повод подбирать смещение на тесте.',
 'Группы риска одинаковы до и после поправки и сформированы исходным ранжированием. Условные интервалы считаются по тестовым кредитам и не учитывают изменение распределения между годами.',
 '',
 'Файлы: metrics.csv — 12/24/36 месяцев; primary.csv — парные разности и интервалы; risk_groups.csv — сравнение внутри пяти групп; receipts.json — параметры, отсечения, результаты проверки. Исходные архивы и строки кредитов в комплект не входят.']
(out/'CALIBRATION_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with ZipFile(out/'diploma-calibration-results.zip','x',ZIP_DEFLATED) as z:
    for s in ['CALIBRATION_RESULTS.md','metrics.csv','primary.csv','risk_groups.csv','receipts.json','calibration_holdouts.png','calibration_risk_groups.png']:z.write(out/s,s)
    z.write(root/'CALIBRATION_PROTOCOL.md','CALIBRATION_PROTOCOL.md')
with ZipFile(out/'diploma-calibration-results.zip') as z:assert z.testzip() is None
print('CAL_REPORT_VERIFIED',out,flush=True)
