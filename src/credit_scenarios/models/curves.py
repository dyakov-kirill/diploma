import numpy as np


def validate_hazards(hazards):
    h=np.asarray(hazards,dtype=float)
    if h.ndim!=3 or h.shape[2]!=3 or h.shape[1]<1:
        raise ValueError('Expected hazards [N,H,3] with H>=1')
    if not np.isfinite(h).all() or np.any(h<0) or not np.allclose(h.sum(2),1,atol=1e-6):
        raise ValueError('Hazards must be finite probabilities summing to one')
    return h


def hazards_to_curves(hazards):
    h=validate_hazards(hazards)
    survival=np.cumprod(h[:,:,0],axis=1)
    previous=np.concatenate([np.ones((len(h),1)),survival[:,:-1]],axis=1)
    incidence=np.cumsum(previous[:,:,None]*h[:,:,1:],axis=1)
    return np.concatenate([survival[:,:,None],incidence],axis=2)
