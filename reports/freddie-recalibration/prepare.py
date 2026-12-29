from pathlib import Path
import pandas as pd
import importlib.util, hashlib, json
d=Path('reports/freddie-recalibration'); d.mkdir(exist_ok=True)
original=Path('reports/freddie-scale-2016/cohort_loader.py').read_text()
a="                    chunks.append(x)"
b="                    if 'raw_cap' in CFG:\n                        x=x.loc[x.period.le(CFG['raw_cap'])].copy()\n                    if not x.empty:\n                        chunks.append(x)"
assert a in original
original=original.replace(a,b).replace('rel.between(0,35)','rel.between(0,CFG.get("max_followup",36)-1)')
(d/'calendar_loader.py').write_text(original)
(d/'protocol.json').write_text(Path('reports/freddie-scale-2016/protocol.json').read_text())
spec=importlib.util.spec_from_file_location('calendar_loader',d/'calendar_loader.py')
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
cfg=loader.CFG.copy()
for y in (2021,2022):
    for h in (36,24,12):
        vintage=y-(h//12+1)
        file=Path.home()/'Downloads'/f'sample_{vintage}.zip'
        loader.CFG=dict(cfg,target_vintage=vintage,test_start=f'{vintage}-07-01',
                        test_end_exclusive=f'{vintage+1}-07-01',min_file_reporting_date=f'{y}-05-01',
                        raw_cap=f'{y}05',max_followup=h)
        frame,audit=loader.load_test(file)
        month=frame.prediction_date.dt.to_period('M')
        assert (month+frame.duration-1).le(pd.Period(f'{y}-05',freq='M')).all()
        assert frame.duration.max()==h
        frame['loan_id']=frame.loan_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest()[:24])
        f=d/f'calibration_{y}_{h}.csv.gz';t=d/f'calibration_{y}_{h}.tmp'
        frame.to_csv(t,index=False,compression='gzip');t.replace(f)
        (d/f'calibration_{y}_{h}.json').write_text(json.dumps(audit,indent=2))
        print('CAL_HISTORY_READY',y,h,len(frame),audit['events'],flush=True)
