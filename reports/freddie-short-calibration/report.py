from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
years=(2023,2024)
rr={y:json.loads((root/f'eval_{y}'/'result.json').read_text()) for y in years}
fr={y:json.loads((root/f'frozen_{y}'/'receipt.json').read_text()) for y in years}
g=pd.concat([pd.read_csv(root/f'eval_{y}'/'groups.csv') for y in years],ignore_index=True)
assert len(g)==10 and all(rr[y]['raw']['2']==rr[y]['corrected']['2'] for y in years)
out=root/'summary';out.mkdir(exist_ok=False)
g.to_csv(out/'risk_groups.csv',index=False)
(out/'receipts.json').write_text(json.dumps({y:dict(frozen=fr[y],evaluation=rr[y]) for y in years},ensure_ascii=False,indent=2))
rows=[]
for y,r in rr.items():
    for method in ('raw','corrected'):
        for c in ('1','2'):rows.append(dict(vintage=y,n=r['n'],cause=c,method=method,**r[method][c]))
pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
pd.DataFrame([dict(vintage=y,n=r['n'],offset=r['applied_offset'],passed=r['passed'],**r['effect']) for y,r in rr.items()]).to_csv(out/'primary.csv',index=False)

fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained')
for ax,y in zip(axes,years):
    s=g.loc[g.year.eq(y)].sort_values('group')
    ax.plot(s.group,s.observed,'o-',c='#232831',lw=2.2,label='Наблюдаемая частота (AJ)')
    ax.plot(s.group,s.raw,'o--',c='#7e8795',lw=1.6,label='Исходная модель')
    ax.plot(s.group,s.corrected,'o--',c='#216c83',lw=1.6,label='Модель с поправкой')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title=f"{y} · {rr[y]['n']:,} кредитов".replace(',',' '),xticks=range(1,6),
           xlabel='Группа исходного риска: от низкой к высокой',ylabel='Просрочка 90+ за 12 месяцев',ylim=(0,None))
    ax.grid(axis='y',alpha=.14)
axes[1].legend(frameon=False,fontsize=8)
fig.suptitle('Коррекция 12-месячного риска без изменения прогноза погашения',fontweight='bold')
fig.savefig(out/'default_12m_groups.png',dpi=150);plt.close(fig)

p=lambda x:f'{x:.3%}'.replace('.',',')
fmt=lambda x:f'{x:+.6f}'.replace('.',',')
good=all(r['passed'] for r in rr.values())
lines=['# Калибровка 12-месячного риска на 2023–2024','',
       'Предзаданный критерий выполнен на обоих независимых тестах.' if good else 'Предзаданный критерий не выполнен на обеих независимых когортах.',
       '',
       'Базовая нейросеть не переобучалась. Поправка меняет только распределение вероятности между просрочкой 90+ и отсутствием событий на 12 месяцах. Вероятность полного досрочного погашения осталась тождественной исходному прогнозу для каждого кредита. Перед применением поправка проходит проверку на отдельной прошлой части когорты; если не проходит, остаётся исходная модель.',
       '', '## На двух независимых выборках', '',
       '| Год | Кредитов | Наблюдалось 90+ | Без поправки | После поправки | Δ абсолютного разрыва, п.п. | Δ Brier дефолта |',
       '|---|---:|---:|---:|---:|---:|---:|']
for y,r in rr.items():
    a=r['raw']['1'];b=r['corrected']['1'];e=r['effect']
    lines.append(f"| {y} | {r['n']} | {p(a['observed'])} | {p(a['predicted'])} | {p(b['predicted'])} | {fmt(e['delta_gap']*100)} | {fmt(e['delta_brier'])} |")
lines+=['','## Что важно для защиты','']
for y,r in rr.items():
    e=r['effect'];a=fr[y]
    lines.append(f"- {y}: по {a['cal_n']} кредитам подобран коэффициент {a['candidate_offset']:.2f}, проверен на {a['guard_n']}; применён {a['applied_offset']:.2f}. Условный парный 95% интервал для изменения абсолютного разрыва: {fmt(e['gap_lo']*100)} … {fmt(e['gap_hi']*100)} п.п.")
lines+=['',
 'Предыдущая двухпараметрическая коррекция на 36 месяцах не прошла тест из-за сильного ухудшения прогноза досрочного погашения. Здесь риск ограничен конструкцией поправки, но результат относится **только к 12 месяцам**. Не применять её на 24 или 36 месяцах без отдельного протокола.',
 'В обоих новых годах остаточная недооценка дефолта существенна; улучшение не означает точную модель. Группы риска одинаковы до и после поправки. Близость общей средней сама по себе не означает точную калибровку всех групп; см. график.',
 'Оценка 90+ — статистический заменитель дефолта в ипотечных данных США. Это историческая проверка прогноза, не измерение того, сокращает ли модель число дефолтов.',
 '',
 'Файлы: metrics.csv — метрики обоих исходов; primary.csv — основные разности и интервалы; risk_groups.csv — калибровка пяти групп; receipts.json — календарные отсечения и контрольные суммы. Сырые данные и отдельные строки кредитов в комплект не входят.']
(out/'SHORT_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with ZipFile(out/'diploma-12m-calibration.zip','x',ZIP_DEFLATED) as z:
    for s in ['SHORT_RESULTS.md','metrics.csv','primary.csv','risk_groups.csv','receipts.json','default_12m_groups.png']:z.write(out/s,s)
    z.write(root/'SHORT_PROTOCOL.md','SHORT_PROTOCOL.md')
with ZipFile(out/'diploma-12m-calibration.zip') as z:assert z.testzip() is None
print('SHORT_REPORT_VERIFIED',out,flush=True)
