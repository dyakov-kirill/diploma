from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from .schema import validate_outcomes
from .models.curves import validate_hazards


@dataclass
class Adapter:
    delta: np.ndarray
    status: str
    counts: tuple
    penalties: np.ndarray

    def transform(self,hazards):
        h=validate_hazards(hazards)
        return softmax(np.log(np.clip(h,1e-15,1))+np.r_[0.,self.delta],axis=2)


def fit_adapter(base_model,short_history,config=None,adaptive=True,regularization=.1,strength=10.):
    if config:
        adaptive=config.get('adaptive',adaptive); regularization=config.get('regularization',regularization); strength=config.get('strength',strength)
    if regularization<=0 or strength<0: raise ValueError('Positive regularization and nonnegative strength required')
    if short_history.empty: return Adapter(np.zeros(2),'insufficient_data',(0,0),np.full(2,regularization))
    validate_outcomes(short_history)
    d=short_history.duration.to_numpy(int); e=short_history.event.to_numpy(int)
    h=base_model.predict_hazards(short_history,int(d.max()))
    indices=np.repeat(np.arange(len(d)),d); months=np.concatenate([np.arange(t) for t in d])
    logs=np.log(np.clip(h[indices,months],1e-15,1))
    labels=np.zeros(len(indices),dtype=int); labels[np.cumsum(d)-1]=e
    counts=np.array([np.sum(e==k) for k in (1,2)])
    penalties=regularization*(1+strength/(counts+1)) if adaptive else np.full(2,regularization)
    def objective(delta):
        logits=logs+np.r_[0.,delta]
        loss=np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(labels)),labels])+np.dot(penalties,delta**2)
        residual=softmax(logits,axis=1); residual[np.arange(len(labels)),labels]-=1
        gradient=residual[:,1:].mean(0)+2*penalties*delta
        return loss,gradient
    fit=minimize(objective,np.zeros(2),jac=True,method='L-BFGS-B',bounds=[(-5,5),(-5,5)])
    if not fit.success or not np.isfinite(fit.x).all():
        return Adapter(np.zeros(2),'optimization_failed',tuple(counts),penalties)
    return Adapter(fit.x,'ok' if np.all(counts>0) else 'rare_events',tuple(counts),penalties)
