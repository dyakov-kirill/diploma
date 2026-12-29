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
r=json.loads((root/'results'/'evaluation.json').read_text())
f=json.loads((root/'frozen.json').read_text())
out=root/'summary';out.mkdir(exist_ok=False)
rows=[]
for h,v in r.items():
    for cause in ('1','2'):
        a=v['raw'][cause];b=v['corrected'][cause];tb=v['comparison']
        rows.append(dict(horizon=int(h),n=v['n'],cause=int(cause),observed=a['observed'],original=a['predicted'],
            corrected=b['predicted'],raw_auc=a['auc'],corrected_auc=b['auc'],raw_brier=a['brier'],corrected_brier=b['brier'],
            gap_delta=tb['gap'+cause]['delta'],gap_lo=tb['gap'+cause]['lo'],gap_hi=tb['gap'+cause]['hi']))
table=pd.DataFrame(rows)
assert len(table)==4 and table.notna().all().all()
np.testing.assert_allclose(table.query('cause==1').raw_auc,table.query('cause==1').corrected_auc)
table.to_csv(out/'metrics.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
for ax,x in zip(axes.ravel(),table.itertuples()):
    disabled=f['fits'][str(x.horizon)]['shrinkage']==0
    vals=[x.original,x.observed] if disabled else [x.original,x.corrected,x.observed]
    labels=['Исходный прогноз','Наблюдалось'] if disabled else ['До поправки','С поправкой','Наблюдалось']
    colors=['#226c84','#333b47'] if disabled else ['#8c94a3','#226c84','#333b47']
    ax.bar(range(len(vals)),vals,color=colors,width=.58)
    ax.set(title=f"{x.horizon} мес. · {'Просрочка 90+ дней' if x.cause==1 else 'Досрочное погашение'}",
          xticks=range(len(vals)),xticklabels=labels,
          ylim=(0,max(vals)*1.25),ylabel='Вероятность')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.14)
fig.suptitle('На новых кредитах 2025 сохранён исходный прогноз',fontweight='bold')
fig.supxlabel('6 мес. — июль–декабрь; 12 мес. — только июль, отдельная описательная проверка',fontsize=9)
fig.savefig(out/'rank-preserving-calibration.png',dpi=150);plt.close(fig)

p=lambda x:f'{x:.3%}'.replace('.',',')
fmt=lambda x:f'{x:+.6f}'.replace('.',',')
primary=r['6']
lines=['# Калибровка с сохранением ранжирования','',
    'Основной критерий выполнен на 6 месяцах.' if primary['meets_primary'] else 'Основной критерий на 6 месяцах не выполнен.',
    '',
    'Вес нейросети не менялся. Поправки сдвигают вероятность дефолта одной монотонной функцией и корректируют досрочное погашение среди остальных исходов. Порядок кредитов по дефолтному риску и AUC дефолта сохраняются. Модель выдаёт три вероятности с суммой 100%.',
    '',
    '| Горизонт | Исход | N | Наблюдалось | Без поправки | С поправкой | Δ разрыва, п.п. |',
    '|---|---|---:|---:|---:|---:|---:|']
for x in table.itertuples():
    lines.append(f"| {x.horizon} | {'Просрочка 90+' if x.cause==1 else 'Досрочное погашение'} | {x.n} | {p(x.observed)} | {p(x.original)} | {p(x.corrected)} | {fmt(x.gap_delta*100)} |")
lines+=['','## По протоколу']
for c in (1,2):
    k=str(c);g=primary['comparison']['gap'+k];b=primary['comparison']['brier'+k]
    lines.append(f"- 6 месяцев, {'просрочка 90+' if c==1 else 'погашение'}: Δ разрыва {fmt(g['delta']*100)} п.п. (парный условный 95% интервал {fmt(g['lo']*100)} … {fmt(g['hi']*100)} п.п.); Δ Brier {fmt(b['delta'])}.")
lines += ['', '## Почему поправка не была применена',
          'Ещё до теста правило остановило обе поправки. На 6 месяцах кандидаты ухудшали историческую ошибку досрочного погашения; на 12 месяцах — историческую ошибку дефолта. Поэтому тестовые прогнозы совпали с исходными, а не изменились после просмотра теста.',
          'В независимой 6-месячной выборке было 20 случаев просрочки 90+, в июльской 12-месячной — 9. Это ограничивает точность выводов о дефолте.']
for h,x in f['fits'].items():
    lines.append(f"- История для {h} месяцев: {x['fit_n']} на подборе, {x['guard_n']} на внутренней проверке; доля поправки, прошедшая проверку: {x['shrinkage']:.2f}.")
lines+=['',
 'Горизонт 6 месяцев проверен на ранее не использованных кредитах, начавших наблюдение в июле–декабре 2025. Для 12 месяцев полное наблюдение по календарю доступно только для июля. Это подмножество 6-месячной проверки, а не вторая независимая выборка. Коэффициенты для двух горизонтов подобраны отдельно и не образуют общую скорректированную кривую.',
 'Калибровка в историческом тесте не доказывает переносимость в другой период. Условные интервалы отражают разброс на тестовых кредитах, а не неопределённость при повторном обучении модели. Просрочка 90+ не равна денежному убытку; прогноз не является решением по кредиту.',
 '',
 'Таблицы и график в архиве агрегированы, строки отдельных кредитов не включены.']
(out/'RANK_CALIBRATION_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with ZipFile(out/'diploma-ranking-calibration.zip','x',ZIP_DEFLATED) as z:
    for s in ['RANK_CALIBRATION_RESULTS.md','metrics.csv','rank-preserving-calibration.png']:z.write(out/s,s)
    z.write(root/'PROTOCOL.md','PROTOCOL.md')
    z.write(root/'frozen.json','calibration_receipt.json')
    z.write(root/'results'/'evaluation.json','evaluation.json')
with ZipFile(out/'diploma-ranking-calibration.zip') as z:assert z.testzip() is None
print('RANK_CAL_REPORT_VERIFIED',out,flush=True)
