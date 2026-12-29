from pathlib import Path
import pandas as pd
import hashlib, importlib.util, json
d=Path('reports/freddie-recency');d.mkdir(exist_ok=True)
src=d.parent/'freddie-scale-2016'/'cohort_loader.py'
spec=importlib.util.spec_from_file_location('cohort_loader',src)
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
cfg=loader.CFG.copy()
for y in (2016,2017):
    file=Path.home()/'Downloads'/f'sample_{y}.zip'
    loader.CFG=dict(cfg,target_vintage=y,test_start=f'{y}-01-01',test_end_exclusive='2017-07-01',
                    min_file_reporting_date='2020-05-01')
    loans,counts=loader.load_test(file)
    loans['loan_id']=loans.loan_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest()[:24])
    assert loans.loan_id.is_unique
    tmp=d/f'training_{y}.tmp'; loans.to_csv(tmp,index=False,compression='gzip')
    tmp.replace(d/f'training_{y}.csv.gz')
    (d/f'training_{y}.json').write_text(json.dumps(counts,indent=2))
    print('HISTORICAL_ONLY',y,len(loans),flush=True)
