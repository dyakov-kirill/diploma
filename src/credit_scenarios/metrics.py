"""Competing-risk evaluation on a discrete monthly grid.

Censor time means the last fully observed month. Events occur within a month;
censoring is applied at its end. G_ge(t)=P(C>=t) therefore uses left limits.
AUC controls include both competing events and event-free survivors at t.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


def _outcomes(d,e):
    d=np.asarray(d,dtype=float); e=np.asarray(e,dtype=float)
    if d.ndim!=1 or e.shape!=d.shape or not len(d) or not np.isfinite(d).all() or np.any(d<1) or np.any(d!=np.floor(d)) or not np.isin(e,[0,1,2]).all():
        raise ValueError('Invalid outcomes')
    return d.astype(int),e.astype(int)


@dataclass
class CensoringKM:
    times: np.ndarray
    after: np.ndarray

    @classmethod
    def fit(cls,durations,events):
        d,e=_outcomes(durations,events); times=np.unique(d); g=1.; after=[]
        for t in times:
            # Terminal events within t precede censoring at the end of t.
            risk=np.sum(d>=t)-np.sum((d==t)&(e>0))
            c=np.sum((d==t)&(e==0))
            if risk: g*=1-c/risk
            after.append(g)
        return cls(times,np.array(after))

    def g_ge(self,t):
        t=np.asarray(t)
        indices=np.searchsorted(self.times,t,side='left')-1
        return np.where(indices<0,1.,self.after[np.maximum(indices,0)])


def _weights(d,e,t,km,min_g):
    terminal=(d<=t)&(e>0)
    followed=(d>=t)&~terminal
    known=terminal|followed
    g=km.g_ge(np.where(terminal,d,t))
    if np.any(g[known]<min_g) or (float(km.g_ge(t))<min_g):
        return None
    weights=np.zeros(len(d)); weights[known]=1/g[known]
    return weights


def _prediction(p,n):
    p=np.asarray(p,dtype=float)
    if p.shape!=(n,) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Expected finite aligned probabilities')
    return p


def brier_score(prediction,durations,events,horizon,cause,censoring_model,min_g=.05):
    d,e=_outcomes(durations,events); p=_prediction(prediction,len(d))
    if cause not in (1,2) or horizon<1: raise ValueError('Invalid cause/horizon')
    w=_weights(d,e,horizon,censoring_model,min_g)
    if w is None or not np.any(w): return float('nan')
    y=((d<=horizon)&(e==cause)).astype(float)
    return float(np.mean(w*(y-p)**2))


def cumulative_auc(prediction,durations,events,horizon,cause,censoring_model,min_g=.05):
    d,e=_outcomes(durations,events); p=_prediction(prediction,len(d))
    if cause not in (1,2) or horizon<1: raise ValueError('Invalid cause/horizon')
    w=_weights(d,e,horizon,censoring_model,min_g)
    if w is None: return float('nan')
    case=(d<=horizon)&(e==cause)&(w>0); control=(~case)&(w>0)
    if not case.any() or not control.any(): return float('nan')
    # Weighted rank calculation avoids an N_case x N_control allocation.
    order=np.argsort(p[control]); cp=p[control][order]; cw=w[control][order]
    cumulative=np.r_[0,np.cumsum(cw)]
    lower=np.searchsorted(cp,p[case],side='left'); upper=np.searchsorted(cp,p[case],side='right')
    wins=cumulative[lower]+.5*(cumulative[upper]-cumulative[lower])
    return float(np.dot(w[case],wins)/(w[case].sum()*cw.sum()))


def aj_incidence(durations,events,horizon,cause):
    d,e=_outcomes(durations,events); s=1.; f=0.
    for t in np.unique(d[d<=horizon]):
        risk=np.sum(d>=t)
        f+=s*np.sum((d==t)&(e==cause))/risk
        s*=1-np.sum((d==t)&(e>0))/risk
    if np.max(d)<horizon and s>1e-12: return float('nan')
    return float(f)


def calibration_table(prediction,durations,events,horizon,cause,bins=5):
    d,e=_outcomes(durations,events); p=_prediction(prediction,len(d))
    if bins<1: raise ValueError('bins must be positive')
    edges=np.unique(np.quantile(p,np.linspace(0,1,bins+1)))
    groups=np.searchsorted(edges[1:-1],p,side='right')
    rows=[]
    for group in np.unique(groups):
        mask=groups==group
        rows.append(dict(group=int(group),n=int(mask.sum()),predicted=float(p[mask].mean()),
                         observed=aj_incidence(d[mask],e[mask],horizon,cause)))
    return pd.DataFrame(rows)


def evaluate(curves,outcomes,censoring_model=None,horizons=(12,24,36)):
    d,e=_outcomes(outcomes.duration,outcomes.event)
    if len(curves)!=len(d): raise ValueError('Prediction/outcome alignment mismatch')
    km=censoring_model or CensoringKM.fit(d,e)
    rows=[]
    for t in horizons:
        if t<1 or t>curves.shape[1]: raise ValueError('Unsupported forecast horizon')
        for k in (1,2):
            p=curves[:,t-1,k]
            bs=brier_score(p,d,e,t,k,km)
            rows.append(dict(horizon=t,cause=k,brier=bs,auc=cumulative_auc(p,d,e,t,k,km),
                             status='ok' if np.isfinite(bs) else 'insufficient_followup'))
    return pd.DataFrame(rows)


def paired_brier_interval(a,b,outcomes,horizon,cause,repeats=200,seed=42):
    """Percentile interval for BS(a)-BS(b), resampling loans and refitting G."""
    rng=np.random.default_rng(seed); differences=[]; n=len(outcomes)
    for _ in range(repeats):
        ix=rng.integers(0,n,n); f=outcomes.iloc[ix]; km=CensoringKM.fit(f.duration,f.event)
        av=brier_score(np.asarray(a)[ix],f.duration,f.event,horizon,cause,km)
        bv=brier_score(np.asarray(b)[ix],f.duration,f.event,horizon,cause,km)
        if np.isfinite(av-bv): differences.append(av-bv)
    if len(differences)<max(10,repeats//2): return (float('nan'),float('nan'))
    return tuple(np.quantile(differences,[.025,.975]))
