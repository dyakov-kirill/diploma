from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from credit_scenarios.metrics import CensoringKM,cumulative_auc
from credit_scenarios.models.mlp import MLPModel

HERE=Path(__file__).resolve().parent
r=runpy.run_path(str(HERE/'refresh.py'))
rec=r['verify']()
loader=r['imp']('calendar_loader',r['CAL']/'calendar_loader.py')
loader.CFG=dict(loader.CFG,target_vintage=2025,test_start='2025-01-01',test_end_exclusive='2025-07-01',
           min_file_reporting_date='2026-05-01',raw_cap='202605',max_followup=12)
f,audit=loader.load_test(Path.home()/'Downloads/sample_2025.zip')
s=r['short'];o=s.adjust(s.get_probs(s.cal.base(),f),rec['older_adjustment'])
n=s.get_probs(MLPModel.load(HERE/'frozen/refreshed.pkl'),f)
d=f.duration.to_numpy();e=f.event.to_numpy()
def effect(ix,c):
    dd,ee=d[ix],e[ix];k=CensoringKM.fit(dd,ee)
    a=cumulative_auc(o[ix,c],dd,ee,12,c,k);b=cumulative_auc(n[ix,c],dd,ee,12,c,k)
    return b-a
gen=np.random.default_rng(591)
allix=np.arange(len(f))
v=np.array([[effect(ix,c) for c in (1,2)] for ix in [gen.integers(0,len(f),len(f)) for j in range(300)]])
assert np.isfinite(v).all()
low,high=np.quantile(v,[.025,.975],axis=0)
out=pd.DataFrame([dict(cause=c,delta_auc=effect(allix,c),lo=low[c-1],hi=high[c-1],role='secondary_exploratory') for c in (1,2)])
out.to_csv(HERE/'results'/'ranking_ci.csv',index=False)
print('RANKING_SECONDARY_OK\n'+out.to_string(index=False),flush=True)
