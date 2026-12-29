from pathlib import Path
import json
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
r=json.loads((root/'results'/'evaluation.json').read_text())
f=json.loads((root/'frozen'/'receipt.json').read_text())
m=pd.read_csv(root/'results'/'metrics.csv')
g=pd.read_csv(root/'results'/'risk_groups.csv')
assert len(m)==8 and len(g)==20 and m.brier.notna().all()
names={'old':'Старая MLP','old_corrected':'Старая + поправка','refreshed':'Обновлённая MLP','recent_frequency':'Недавняя частота'}
colors=['#858c97','#ad6574','#277389','#807a51']
out=root/'summary';out.mkdir(exist_ok=False)
fig,axes=plt.subplots(1,2,figsize=(11.8,4.4),layout='constrained')
for c,ax in zip((1,2),axes):
    x=m.loc[m.cause.eq(c)].set_index('model').loc[list(names)]
    a=x.observed.iloc[0]
    ax.bar(range(4),x.predicted,color=colors,width=.64)
    ax.axhline(a,color='#202633',linestyle='--',linewidth=1.5,label='Наблюдалось')
    ax.set(title='Просрочка 90+ дней' if c==1 else 'Досрочное погашение',ylabel='Накопленная вероятность, 12 мес.',
           xticks=range(4),xticklabels=list(names.values()),ylim=(0,max(a,x.predicted.max())*1.25))
    ax.tick_params(axis='x',labelrotation=17)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',alpha=.14);ax.legend(frameon=False,fontsize=7)
fig.suptitle('Новые кредиты 2025: контрольный тест после обновления модели',fontweight='bold')
fig.savefig(out/'holdout_2025.png',dpi=150);plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
x=g.loc[g.method.eq('refreshed')].sort_values('group')
ax.plot(x.group,x.observed,'o-',color='#232833',lw=2.2,label='Наблюдалось')
for method,color in [('old_corrected',colors[1]),('refreshed',colors[2]),('recent_frequency',colors[3])]:
    x=g.loc[g.method.eq(method)].sort_values('group')
    ax.plot(x.group,x.predicted,'o--',color=color,lw=1.5,label=names[method])
ax.set(title='Риск 90+ за 12 месяцев по пяти группам · 2025',xlabel='Группа по прогнозу обновлённой модели: от низкого к высокому',
       ylabel='Вероятность',xticks=range(1,6),ylim=(0,None));ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis='y',alpha=.15);ax.legend(frameon=False,fontsize=8)
fig.savefig(out/'holdout_2025_groups.png',dpi=150);plt.close(fig)

p=lambda x:f'{x:.3%}'.replace('.',',')
fmt=lambda x:f'{x:+.7f}'.replace('.',',')
a=r['scores']; old=a['old_corrected']['1']; new=a['refreshed']['1']; hist=a['recent_frequency']['1']
head='Обновление выдержало все заранее заданные критерии сопоставления.' if r['success'] else 'Обновление не выдержало весь заранее заданный набор критериев.'
lines=['# Итог для диплома: прогноз и калибровка риска погашения','',
       head,'',
       f"В независимом тесте {r['audit']['included_n']:,} кредитов 2025 года. Дата фиксации прогноза — 1 января 2025 года. Новая MLP обучена на {f['train']['n']:,} более свежих кредитах; простая частота оценена отдельно по {f['historical']['n']:,} кредитам.".replace(',',' '),
       '',
       '## Прогноз на 12 месяцев',
       '',
       '| Вариант | Дефолт 90+ | Brier дефолта | AUC дефолта | Досрочное погашение | Brier погашения |',
       '|---|---:|---:|---:|---:|---:|']
for k,n in names.items():
    u,v=a[k]['1'],a[k]['2']
    lines.append(f"| {n} | {p(u['predicted'])} | {u['brier']:.7f} | {u['auc']:.3f} | {p(v['predicted'])} | {v['brier']:.7f} |")
lines.append(f"| Наблюдавшаяся доля (AJ) | {p(old['observed'])} | — | — | {p(a['refreshed']['2']['observed'])} | — |")
e=r['default_vs_legacy'];c=r['default_vs_frequency'];b=r['prepay_vs_legacy']
u=pd.read_csv(root/'results'/'ranking_ci.csv').set_index('cause')
assert len(u)==2
lines+=['',
    '## Что получилось',
    'Обновлённая нейросеть гораздо лучше ранжирует просрочку 90+ и досрочное погашение. У досрочного погашения снижается и Brier, однако устойчивое сокращение средней ошибки вероятности дефолта по основному критерию не показано. Обновлённая модель уже переоценивает дефолт; простая недавняя частота даёт близкую среднюю, но не умеет ранжировать кредиты.',
    f"Дополнительная оценка ранжирования: Δ AUC дефолта {u.loc[1,'delta_auc']:+.3f} (95% условный интервал {u.loc[1,'lo']:+.3f} … {u.loc[1,'hi']:+.3f}), досрочного погашения {u.loc[2,'delta_auc']:+.3f} ({u.loc[2,'lo']:+.3f} … {u.loc[2,'hi']:+.3f}). Это не первичная метрика; в тестовой когорте 56 наблюдаемых дефолтов.",
    '', '## Формулировка для защиты',
    '«Обновление модели на более свежих данных улучшило индивидуальное ранжирование риска на независимой когорте 2025 года. Улучшение ранжирования не означает точности абсолютных вероятностей: модель с обновлением уже переоценивает среднюю долю дефолтов. Поэтому качество ранжирования и калибровку я оцениваю отдельно».',
    '', '## По протоколу',
    f"- Новая MLP против старой с поправкой: Δ абсолютного разрыва дефолта {fmt(100*e['delta_gap'])} п.п., условный 95% интервал {fmt(100*e['gap_lo'])} … {fmt(100*e['gap_hi'])} п.п.; Δ Brier дефолта {fmt(e['delta_brier'])}, погашения {fmt(b['delta'])}.",
    '- Остаточный разрыв дефолта ≤ 0,10 п.п.: '+('да.' if r['practical_gap_at_most_0_1pp'] else 'нет.'),
    f"- Новая MLP против недавней частоты: Δ Brier дефолта {fmt(c['delta_brier'])}, условный 95% интервал {fmt(c['brier_lo'])} … {fmt(c['brier_hi'])}. Простая частота не ранжирует отдельных клиентов (AUC 0,5).",
    '', '## Как связать с предыдущими экспериментами',
    '1. В неизменном календарном срезе больше старых кредитов не улучшило прогноз на 2017–2018.',
    '2. При равном объёме более свежие данные снизили Brier обоих исходов на 2019–2020, но калибровка дефолта осталась слабой.',
    '3. Общая 36-месячная поправка на 2021–2022 ухудшила прогноз погашения. Ограниченная 12-месячная поправка уменьшила недооценку на 2023–2024 и сохранила вероятность погашения каждого кредита, но оставила крупный разрыв.',
    '4. Новый эксперимент отделяет обновление модели от простой недавней частоты и проверяет его на ещё не использованных кредитах 2025.',
    '',
    'Нельзя переносить этот результат на 24/36 месяцев: оценки здесь относятся к 12 месяцам. Данные — ипотека США; 90+ дней просрочки — заменитель дефолта, а не убытка. Сравнение подтверждает качество агрегированного прогноза на данной когорте, а не то, что модель снизила число дефолтов.',
    '',
    'В архиве только итоговые показатели, графики и протокол. Веса и исполняемые скрипты находятся рядом с отчётом на Mac.']
(out/'THESIS_FINAL_2025.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with ZipFile(out/'diploma-final-validation-2025.zip','x',ZIP_DEFLATED) as z:
    for s in ['THESIS_FINAL_2025.md','holdout_2025.png','holdout_2025_groups.png']:z.write(out/s,s)
    for s in ['metrics.csv','risk_groups.csv','evaluation.json','ranking_ci.csv']:z.write(root/'results'/s,s)
    z.write(root/'REFRESH_PROTOCOL.md','REFRESH_PROTOCOL.md')
    z.write(root/'frozen'/'receipt.json','training_receipt.json')
with ZipFile(out/'diploma-final-validation-2025.zip') as z:assert z.testzip() is None
print('REFRESH_REPORT_VERIFIED',out,flush=True)
