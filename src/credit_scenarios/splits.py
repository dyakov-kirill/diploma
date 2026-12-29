"""As-of outcome truncation and reproducible loan-level partitioning."""
import numpy as np
import pandas as pd
from .schema import validate_outcomes


def asof(loans, cutoff):
    validate_outcomes(loans)
    out=loans.copy()
    entry=pd.to_datetime(out.prediction_date).dt.to_period('M')
    cut=pd.Period(cutoff,freq='M')
    available=np.array([cut.ordinal-t.ordinal+1 for t in entry])
    mask=available>0; out=out.loc[mask].copy(); available=available[mask]
    future=out.duration.to_numpy()>available
    out.loc[future,'event']=0
    out.loc[future,'duration']=available[future]
    if 'stop_reason' in out:
        out.loc[future,'stop_reason']='asof'
    return out.reset_index(drop=True)


def split_ids(ids, fraction=.5, seed=42):
    if not 0<fraction<1: raise ValueError('fraction must be between 0 and 1')
    ids=sorted(set(str(i) for i in ids))
    order=np.random.default_rng(seed).permutation(len(ids))
    n=int(len(ids)*fraction)
    return ([ids[i] for i in order[:n]], [ids[i] for i in order[n:]])
