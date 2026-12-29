from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse, contextlib, io, json
import numpy as np
import pandas as pd
import forward

HERE=Path(__file__).resolve().parent

def demo():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    df=pd.read_csv(HERE/'frozen/demo.csv')
    x=df.loc[df.variant.eq('base')].set_index('month').reindex(range(37))
    x.loc[0,['survival','default','prepayment']]=[1,0,0]
    assert np.allclose(x[['survival','default','prepayment']].sum(axis=1),1)
    fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained')
    p=x.index.to_numpy()
    ax.stackplot(p,x.survival,x.prepayment,x.default,
                 labels=['Ни дефолта, ни досрочного погашения','Полное досрочное погашение','Просрочка 90+ дней'],
                 colors=['#d9ecee','#4a9297','#c65466'],alpha=.96)
    for i in [12,24,36]: ax.axvline(i,color='#315066',ls=':',alpha=.56,lw=.8)
    ax.set(xlim=(0,36),ylim=(0,1),xticks=[0,12,24,36],xlabel='Месяцы от начала наблюдения',ylabel='Вероятность',title='Три сценария погашения одного вымышленного кредита')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='lower left',frameon=True,fontsize=8,ncol=1)
    fig.supxlabel('FICO 720 · LTV 80% · ставка 4,25%. Доли в каждом срезе складываются в 100%. Исходная модель MLP.',fontsize=9)
    fig.savefig(HERE/'demo_for_defense.png',dpi=150)
    plt.close(fig)
    print('DEMO_36',x.loc[36,['survival','default','prepayment']].round(6).to_dict(),flush=True)

def summarize(dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    m=pd.read_csv(dest/'metrics.csv')
    p=pd.read_csv(dest/'primary.csv')
    report=json.loads((dest/'evaluation_receipt.json').read_text())
    assert len(m)==84 and len(p)==2
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for ax,c,name in zip(axes,(1,2),('Дефолт 90+ дней','Полное досрочное погашение')):
        sub=m.loc[m.cause.eq(c)&m.model.eq('mlp')]
        ref=sub.drop_duplicates('horizon').sort_values('horizon')
        ax.plot(ref.horizon,ref.observed,'o-',color='#222222',label='Частота (Aalen–Johansen)')
        for k,caption,col in [('base','Без поправки','#4a9297'),('fixed_12','Постоянный штраф','#3871a6'),('adaptive_12','Адаптивный штраф','#a8436d')]:
            t=sub.loc[sub.variant.eq(k)].sort_values('horizon')
            ax.plot(t.horizon,t.mean_predicted,'o--',color=col,label=caption,ms=3)
        ax.set(title=name,xticks=[12,24,36],ylim=(0,None),xlabel='Горизонт, мес.')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y',alpha=.16)
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Новые кредиты винтажа 2016 • неизменённые модели',fontweight='bold')
    fig.savefig(dest/'validation.png',dpi=145);plt.close(fig)
    lines=['# Проверка на будущих кредитах: результат','',
          f"Число тестовых кредитов: {report['audit']['included_n']}. Замороженные настройки: 1 июля 2016 года.",
          '', 'Основное сравнение: MLP, окно 12 месяцев, Brier на 36 месяцах, адаптивный минус постоянный штраф.',
          'Отрицательное значение означает меньшую ошибку. Условные интервалы 97,5%, парный bootstrap по тестовым кредитам.',
          '', '| Исход | Δ Brier | Нижняя граница | Верхняя граница |','|---|---:|---:|---:|']
    for row in p.itertuples():
        lines.append(f"| {'Дефолт 90+' if row.cause==1 else 'Досрочное погашение'} | {row.delta_brier:.7f} | {row.lo:.7f} | {row.hi:.7f} |")
    lines += ['', 'По заранее заданному критерию выигрыш на обоих исходах '+('подтверждён в этой выборке.' if report['primary_both_win'] else 'не подтверждён.'), '',
              'Это ретроспективная имитация прогноза по дате, не наблюдение эффекта кредитных решений.']
    (dest/'VALIDATION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def synthetic_smoke():
    # Deliberately artificial full layout with two competing events and some 36-month survivors.
    with TemporaryDirectory() as tmp:
        root=Path(tmp); archive=root/'sample_2016.zip'; o=[]; p=[]
        for i in range(18):
            ident=f'F16Q3{i:07d}'; first=pd.Period('2017-06',freq='M')
            line=['']*32
            for k,v in {0:str(645+i*8),1:'201706',11:str(62+i*2),12:'4.25',19:ident}.items():line[k]=v
            o.append('|'.join(line))
            terminal=7 if i%3==0 else 17 if i%3==1 else 36
            for t in range(terminal+1):
                line=['']*32
                period=(first+t-1).strftime('%Y%m')
                dq='03' if i%3==0 and t==terminal else '00'
                zbc='01' if i%3==1 and t==terminal else ''
                for k,v in {0:ident,1:period,3:dq,4:str(t),5:str(360-t),8:zbc}.items():line[k]=v
                p.append('|'.join(line))
        with ZipFile(archive,'w') as z:
            z.writestr('sample_orig_2016.txt','\n'.join(o)+'\n');z.writestr('sample_svcg_2016.txt','\n'.join(p)+'\n')
        dest=root/'synthetic_smoke'
        # Not a real holdout; no fake score or archive is written to the project.
        with contextlib.redirect_stdout(io.StringIO()):
            forward.evaluate_archive(archive,dest)
        summarize(dest)
        m=pd.read_csv(dest/'metrics.csv')
        a=json.loads((dest/'evaluation_receipt.json').read_text())
        assert len(m)==84 and set(m.cause)=={1,2} and a['audit']['included_n']==18
        assert (dest/'validation.png').stat().st_size>10000 and (dest/'VALIDATION.md').stat().st_size>400
    print('SYNTHETIC_END_TO_END_OK (not the real archive)',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['demo','smoke','render'])
    p.add_argument('--results',type=Path,default=HERE/'test_results')
    v=p.parse_args()
    if v.action=='demo': demo()
    elif v.action=='smoke': synthetic_smoke()
    else: summarize(v.results)
