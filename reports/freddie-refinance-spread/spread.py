"""Conservative as-of join for Freddie Mac PMMS 30-year rates."""
import numpy as np
import pandas as pd
from credit_scenarios.features import FeatureEncoder

def read_rates(path):
    r=pd.read_csv(path,parse_dates=['observation_date']).rename(columns={'MORTGAGE30US':'market'})
    r.market=pd.to_numeric(r.market,errors='raise')
    if r.observation_date.isna().any() or r.observation_date.duplicated().any() or not r.market.between(0.01,30).all():
        raise ValueError('Missing, duplicate, or invalid PMMS release data')
    return r.sort_values('observation_date')

def attach(f,r):
    dates=pd.DatetimeIndex(f.prediction_date)
    if dates.isna().any(): raise ValueError('Missing prediction date')
    cutoff=dates-pd.Timedelta(days=7)
    i=pd.DatetimeIndex(r.observation_date).searchsorted(cutoff,side='right')-1
    if np.any(i<0): raise ValueError('Historical PMMS does not cover the feature cutoff')
    used=r.iloc[i]
    age=(dates-pd.DatetimeIndex(used.observation_date)).days
    if np.any((age<7)|(age>17)): raise ValueError('Missing recent PMMS release at prediction date')
    return f.assign(pmms_date=used.observation_date.to_numpy(),market_rate=used.market.to_numpy(),
                    refi_spread_pp=f.rate.to_numpy()-used.market.to_numpy())

class SpreadEncoder(FeatureEncoder):
    def fit(self,loans):
        super().fit(loans)
        v=loans.refi_spread_pp.to_numpy(dtype=float)
        self.median=float(np.nanmedian(v))
        v=np.where(np.isnan(v),self.median,v)
        self.center,self.scale=float(v.mean()),float(v.std())
        if not np.isfinite(self.scale) or self.scale<=0: raise ValueError('Invalid training spread')
        return self

    def transform(self,loans):
        x=super().transform(loans)
        v=loans.refi_spread_pp.to_numpy(dtype=float)
        return np.column_stack((x,(np.where(np.isnan(v),self.median,v)-self.center)/self.scale))
