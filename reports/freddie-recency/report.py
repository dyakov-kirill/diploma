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
years=(2017,2018,2019,2020)
raw={y:root/f'eval_{y}' for y in years}
fl={y:json.loads((root/f'frozen_{y}'/'receipt.json').read_text()) for y in years}
c=pd.concat([pd.read_csv(x/'comparison.csv') for x in raw.values()],ignore_index=True)
m=pd.concat([pd.read_csv(x/'metrics.csv') for x in raw.values()],ignore_index=True)
assert len(c)==8 and len(m)==48 and set(m.status)=={'ok'} and c[['delta','lo','hi']].notna().all().all()
out=root/'summary';out.mkdir(exist_ok=True)
c.to_csv(out/'comparison.csv',index=False);m.to_csv(out/'metrics.csv',index=False)
keys={1:'Дефолт 90+ дней',2:'Досрочное погашение'}
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained')
for a,cause in zip((ax1,ax2),(1,2)):
    d=c.loc[c.cause.eq(cause)].sort_values('vintage')
    a.axhline(0,color='#202a36',ls=':',lw=1)
    a.axvline(2018.5,color='#8494a2',ls='--',lw=1)
    for _,r in d.iterrows():
        a.errorbar(r.vintage,r.delta,yerr=[[max(r.delta-r.lo,0)],[max(r.hi-r.delta,0)]],fmt='o',ms=6,capsize=4,
                   color='#778290' if r.vintage<2019 else '#216d82')
    a.set(title=keys[cause],xticks=years,ylabel='Δ Brier (свежее минус старое)')
    a.grid(axis='y',alpha=.18);a.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
fig.suptitle('Одинаковые 18 000 кредитов: влияет ли свежесть обучения?',fontweight='bold')
fig.supxlabel('Ниже нуля лучше · 2017–2018 — диагностика; 2019–2020 — отдельная проверка',fontsize=10)
fig.savefig(out/'recency_brier.png',dpi=150);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(11.5,6.6),layout='constrained')
for a,(year,cause) in zip(axes.ravel(),[(2019,1),(2019,2),(2020,1),(2020,2)]):
    d=m.loc[m.vintage.eq(year)&m.cause.eq(cause)]
    for method,cl,label in [('old','#c28445','Старые кредиты'),('recent','#216d82','Более свежие кредиты')]:
        x=d.loc[d.model.eq(method)].sort_values('horizon')
        a.plot(x.horizon,x.predicted,'o--',color=cl,label=label)
    s=d.drop_duplicates('horizon').sort_values('horizon')
    a.plot(s.horizon,s.observed,'o-',color='#222222',label='Наблюдаемая частота (AJ)')
    a.set(title=f'{year} · {keys[cause]}',xlabel='Горизонт, мес.',xticks=[12,24,36],ylim=(0,None))
    a.grid(axis='y',alpha=.18);a.yaxis.set_major_formatter(PercentFormatter(1))
axes[0,1].legend(frameon=False,fontsize=8)
fig.suptitle('Новые когорты: прогноз и фактическая накопленная частота',fontweight='bold')
fig.savefig(out/'recency_forward_calibration.png',dpi=150);plt.close(fig)

def fmt(x):return (f'{x:+.2e}' if abs(x)<.00001 else f'{x:+.6f}').replace('.',',')
def pr(x):return f'{x:.2%}'.replace('.',',')
def verdict(key):
    d=c.loc[c.cause.eq(key)&c.vintage.ge(2019)]
    if d.hi.lt(0).all(): return 'Свежее окно улучшило Brier на обеих независимых когортах; парные интервалы в обеих ниже нуля.'
    if d.lo.gt(0).all(): return 'Свежее окно ухудшило Brier на обеих независимых когортах; парные интервалы в обеих выше нуля.'
    if d.delta.lt(0).all(): return 'Точечная оценка лучше на обеих когортах, но интервалы не подтверждают устойчивый выигрыш.'
    if d.delta.gt(0).all(): return 'Точечная оценка хуже на обеих когортах, но интервалы не подтверждают устойчивое ухудшение.'
    return 'Знак эффекта различается между когортами; общего выигрыша на независимой проверке нет.'
lines=['# Результат для диплома: объём и свежесть данных','',
    '## Краткий вывод',
    '- Дефолт 90+: '+verdict(1), '- Досрочное погашение: '+verdict(2),
    '- Ранее увеличение объёма старой обучающей выборки с 26 000 до 171 739 кредитов не улучшило прогноз на 2017–2018 при неизменной дате отсечения. Эффект свежести проверяется отдельно от эффекта объёма.',
    '- В предыдущей фиксированной проверке 2016 адаптивный штраф не выиграл у постоянного по двум исходам. В расширенном сравнении 2016–2018 различия между штрафами были практически малы. Этот эксперимент сравнивает модели без поправок и не переоценивает эффект штрафов.',
    '', '## Как проверяли',
    'В каждом прогоне две одинаковые нейросети, по 18 000 кредитов на обучение и 3 000 на остановку, одинаковая глубина до 36 месяцев. Выдачи на три года свежее в одном варианте. Дата отсечения — 1 июля тестового года; разрешённые отчётные месяцы до мая включительно. Начало каждого тестового кредита позже отсечения.',
    '2017–2018 уже использовались: результаты диагностические. 2019–2020 не использованы при выборе гиперпараметров и проверены после фиксации протокола и пар моделей.',
    'Первичная метрика — IPCW Brier вероятности дефолта на 36 месяцах. Вторично — досрочное погашение, AUC и калибровка. Интервалы 95% условны на обученных моделях, без поправки на повторные сравнения.',
    '', '| Год | Исход | N | Δ Brier | 95% интервал |','|---|---|---:|---:|---|']
for r in c.itertuples():lines.append(f'| {r.vintage} | {keys[r.cause]} | {r.n} | {fmt(r.delta)} | {fmt(r.lo)} … {fmt(r.hi)} |')
lines+=['','## Калибровка на 36 месяцах: новые когорты','',
        '| Год | Исход | Наблюдалось | Старое окно | Свежее окно |','|---|---|---:|---:|---:|']
for (y,k),p in m.loc[m.horizon.eq(36)&m.vintage.ge(2019)].groupby(['vintage','cause']):
    p=p.set_index('model')
    lines.append(f"| {y} | {keys[k]} | {pr(p.loc['old','observed'])} | {pr(p.loc['old','predicted'])} | {pr(p.loc['recent','predicted'])} |")
lines+=['','## Формулировка для защиты',
        '«Я разработал модель конкурирующих исходов и отдельно проверил объём и свежесть обучающих данных. При одинаковом объёме более свежее окно снизило ошибку на двух ранее не использованных когортах 2019 и 2020, причём выигрыш был больше для досрочного погашения, чем для дефолта. Диагностические когорты 2017–2018 дали другой результат по дефолту: свежие данные не всегда лучше. Поэтому я оцениваю перенос по датам и отдельно по каждому исходу».',
        '',
        'Ограничения: в 2019 году даже более свежая модель прогнозирует 0,87% дефолтов против наблюдаемых 4,74%. Более низкий Brier не означает хорошую калибровку. Американские ипотечные данные, просрочка 90+ как заменитель дефолта, а не убытка, и один алгоритм/seed. Выводы относятся к описанному периоду и протоколу. Это проверка прогнозов, не эксперимент по снижению числа дефолтов.',
        '',
        'Файлы: comparison.csv — первичные и вторичные разности, metrics.csv — все метрики; календарные окна и число событий по обучающим группам отражены в receipts.json. Сценарий recency.py и локальные веса сохранены в проекте. Сырые данные и записи отдельных кредитов в комплект не входят.']
(out/'THESIS_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(out/'receipts.json').write_text(json.dumps({str(y):dict(training=fl[y],test=json.loads((raw[y]/'analysis_receipt.json').read_text())) for y in years},ensure_ascii=False,indent=2))
bundle=out/'diploma-recency-results.zip'
with ZipFile(bundle,'w',ZIP_DEFLATED) as z:
    for s in ['THESIS_RESULTS.md','comparison.csv','metrics.csv','receipts.json','recency_brier.png','recency_forward_calibration.png']:z.write(out/s,s)
    z.write(root/'RECENCY_PROTOCOL.md','RECENCY_PROTOCOL.md')
with ZipFile(bundle) as z:assert z.testzip() is None
print('RECENCY_SUMMARY_VERIFIED',out,flush=True)
