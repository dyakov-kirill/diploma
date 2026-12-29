"""Train-only preprocessing and on-demand person-month design matrix."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .schema import FEATURES, validate_outcomes


class FeatureEncoder:
    def fit(self,loans):
        x=loans[FEATURES].to_numpy(dtype=float)
        if np.isinf(x).any(): raise ValueError('Infinite feature')
        self.imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
        self.scaler=StandardScaler().fit(self.imputer.fit_transform(x))
        self.lower=np.nanmin(x,axis=0); self.upper=np.nanmax(x,axis=0)
        return self

    def transform(self,loans):
        x=loans[FEATURES].to_numpy(dtype=float)
        if np.isinf(x).any(): raise ValueError('Infinite feature')
        return self.scaler.transform(self.imputer.transform(x))

    def outside(self,loans):
        x=loans[FEATURES].to_numpy(dtype=float)
        return ((x<self.lower)|(x>self.upper)|~np.isfinite(x)).any(axis=1)


def design(encoded,ages,indices,months):
    age=(ages[indices]+months)/360.
    return np.column_stack([encoded[indices],age,age*age,np.log1p(ages[indices]+months)])


def person_month(loans,encoder):
    validate_outcomes(loans)
    if loans.empty: raise ValueError('Cannot train on empty data')
    d=loans.duration.to_numpy(int); e=loans.event.to_numpy(int)
    indices=np.repeat(np.arange(len(loans)),d)
    months=np.concatenate([np.arange(1,t+1) for t in d])
    y=np.zeros(len(indices),dtype=int)
    terminal=np.cumsum(d)-1
    y[terminal]=e
    x=design(encoder.transform(loans),loans.loan_age_at_prediction.to_numpy(float),indices,months)
    return x,y,indices,months


def prediction_design(loans,encoder,months):
    if not isinstance(months,(int,np.integer)) or months<1: raise ValueError('months must be positive integer')
    indices=np.repeat(np.arange(len(loans)),months)
    grid=np.tile(np.arange(1,months+1),len(loans))
    return design(encoder.transform(loans),loans.loan_age_at_prediction.to_numpy(float),indices,grid)
