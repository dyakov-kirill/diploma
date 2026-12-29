from pathlib import Path
import importlib.util
import pandas as pd
import json
import hashlib
root=Path('reports/freddie-rolling-2026-12-10')
root.mkdir(exist_ok=True)
cache=root/'local_cache'
cache.mkdir(exist_ok=True)
module=Path('reports/freddie-pilot-2026-12-10-verified/freddie_pilot.py')
spec=importlib.util.spec_from_file_location('verified_pilot',module)
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
budget=24000
source_sig=hashlib.sha256(module.read_bytes()).hexdigest()
for year in range(2010,2016):
    dest=cache/f'canonical_{year}.csv.gz'; audit=cache/f'audit_{year}.json'
    source=Path(f'sample_{year}.zip'); st=source.stat()
    receipt={'budget':budget,'archive_size':st.st_size,'archive_mtime_ns':st.st_mtime_ns,'loader_sha256':source_sig}
    if dest.exists() and audit.exists() and json.loads(audit.read_text()).get('provenance')==receipt:
        print('REUSE',year,flush=True)
        continue
    loans,counts=pilot.load(year,budget)
    assert loans.loan_id.is_unique and loans.event.isin([0,1,2]).all()
    # Anonymous stable keys keep split reproducibility without retaining vendor IDs in these derived tables.
    loans['loan_id']=loans.loan_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest()[:24])
    tmp=dest.with_name(dest.name+'.tmp')
    loans.to_csv(tmp,index=False,compression='gzip')
    tmp.replace(dest)
    audit.write_text(json.dumps({'provenance':receipt,**counts},ensure_ascii=False,indent=2))
    print('READY',year,len(loans),flush=True)
print('PREPARATION_OK',flush=True)
