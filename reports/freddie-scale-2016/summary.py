from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
YEARS=(2016,2017,2018)
NAMES={'base_volume':'Больше данных для MLP','adapt_volume':'Больше данных для поправки','adaptive_vs_fixed':'Адаптивный против постоянного'}
r=json.loads((HERE/'frozen/receipt.json').read_text())
m=pd.concat([pd.read_csv(HERE/f'test_{y}'/'metrics.csv') for y in YEARS],ignore_index=True)
c=pd.concat([pd.read_csv(HERE/f'test_{y}'/'comparisons.csv') for y in YEARS],ignore_index=True)
assert len(m)==180 and len(c)==18 and set(m.status)=={'ok'} and c[['delta','lo','hi']].notna().all().all()
audit={y:json.loads((HERE/f'test_{y}'/'test_receipt.json').read_text())['audit'] for y in YEARS}
out=HERE/'summary'
out.mkdir(exist_ok=True)
m.to_csv(out/'metrics.csv',index=False)
c.to_csv(out/'comparisons.csv',index=False)
fmt=lambda f:(f'{f:+.2e}' if 0<abs(f)<1e-5 else f'{f:+.6f}').replace('.',',')
p=lambda f:f'{f:.2%}'.replace('.',',')
lines=['# Помогает ли больший объём данных?','',
   'Модель MLP и поправки зафиксированы на 1 июля 2016 года. Во всех сравнениях использовались отчёты до мая 2016, одинаковые признаки, параметры обучения и валидационные кредиты. Проверка 2016 была диагностической; 2017 и 2018 проверены отдельно без переобучения. Это проверка переноса одной замороженной модели, а не ежегодного обновления.',
   '',
   f"Обучение: {r['bases']['small']['n']} → {r['bases']['full']['n']} кредитов, {r['bases']['small']['default']} → {r['bases']['full']['default']} дефолтов. Поправка за 12 месяцев: {r['adjustment']['small']['12']['n']} → {r['adjustment']['full']['12']['n']} кредитов, {r['adjustment']['small']['12']['default']} → {r['adjustment']['full']['12']['default']} дефолтов.",
   '','## Brier на 36 месяцах','',
   'Отрицательное Δ означает меньшую ошибку. Интервалы 95% условны на обученных моделях и конкретной когорте, без поправки на множественные сравнения.',
   '','| Год | Сравнение | Исход | Δ Brier | Интервал |','|---|---|---|---:|---|']
for row in c.itertuples():
    lines.append(f"| {row.vintage} | {NAMES[row.comparison]} | {'Дефолт 90+' if row.cause==1 else 'Досрочное погашение'} | {fmt(row.delta)} | {fmt(row.lo)} … {fmt(row.hi)} |")
lines+=['','## Калибровка дефолта на 36 месяцах','',
        '| Год | Наблюдалось | Меньшая выборка, без поправки | Полная выборка, без поправки |','|---|---:|---:|---:|']
for y in YEARS:
    a=m.loc[m.vintage.eq(y)&m.horizon.eq(36)&m.cause.eq(1)].set_index('model')
    lines.append(f"| {y} | {p(a.loc['small_base','observed'])} | {p(a.loc['small_base','mean_predicted'])} | {p(a.loc['full_base','mean_predicted'])} |")
lines+=['','Скрипт расчёта: scale.py в папке эксперимента. Таблицы содержат только агрегаты, без строк отдельных кредитов.']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
fig,axes=plt.subplots(2,3,figsize=(12,6.6),layout='constrained')
for k,cause in enumerate([1,2]):
    for j,key in enumerate(NAMES):
        ax=axes[k,j]
        part=c.loc[c.cause.eq(cause)&c.comparison.eq(key)].sort_values('vintage')
        ax.axhline(0,color='#303a43',lw=1,ls=':')
        lo=np.maximum(part.delta-part.lo,0);hi=np.maximum(part.hi-part.delta,0)
        ax.errorbar(part.vintage,part.delta,yerr=[lo,hi],fmt='o',ms=5,capsize=4,color=['#286f87','#9b4a66'][k])
        ax.set(xticks=YEARS,title=NAMES[key] if k==0 else '')
        if j==0: ax.set_ylabel('Дефолт 90+ дней\nΔ Brier' if k==0 else 'Досрочное погашение\nΔ Brier')
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
        ax.grid(axis='y',alpha=.16)
fig.suptitle('Что изменил больший объём данных • горизонт 36 месяцев',fontweight='bold')
fig.supxlabel('Ниже нуля лучше · 2016 — диагностика; 2017/2018 — независимая проверка',fontsize=10)
fig.savefig(out/'data_volume_effects.png',dpi=145);plt.close(fig)
with ZipFile(out/'data-volume-results.zip','w',ZIP_DEFLATED) as z:
    for name in ['RESULTS.md','metrics.csv','comparisons.csv','data_volume_effects.png']:
        z.write(out/name,name)
    z.write(HERE/'SCALE_PROTOCOL.md','SCALE_PROTOCOL.md')
with ZipFile(out/'data-volume-results.zip') as z: assert z.testzip() is None
print('SUMMARY_VERIFIED',out,flush=True)
