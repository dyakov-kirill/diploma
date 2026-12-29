from pathlib import Path
import pandas as pd
import importlib.util, hashlib, json
d=Path('reports/freddie-refresh-2025'); d.mkdir(exist_ok=True)
src=Path('reports/freddie-recalibration/calendar_loader.py')
spec=importlib.util.spec_from_file_location('calendar_loader',src)
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
cfg=loader.CFG.copy()
for y in (2021,2022,2023):
    loader.CFG=dict(cfg,target_vintage=y,test_start='2022-01-01',test_end_exclusive='2024-01-01',
                    min_file_reporting_date='2024-11-01',raw_cap='202411',max_followup=12)
    z=Path.home()/'Downloads'/f'sample_{y}.zip'
    loans,audit=loader.load_test(z)
    loans['loan_id']=loans.loan_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest()[:24])
    assert (loans.prediction_date.dt.to_period('M')+loans.duration-1).le(pd.Period('2024-11',freq='M')).all()
    assert loans.loan_id.is_unique
    t=d/f'loans_{y}.tmp';loans.to_csv(t,index=False,compression='gzip')
    t.replace(d/f'loans_{y}.csv.gz')
    (d/f'audit_{y}.json').write_text(json.dumps(audit,indent=2))
    print('HISTORY_READY',y,len(loans),audit['events'],flush=True)
