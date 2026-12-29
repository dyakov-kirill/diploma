import numpy as np
from credit_scenarios.models.curves import hazards_to_curves

def endpoint(flat,h):
    p=np.asarray(flat,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)%h: raise ValueError('Bad person-month output dimensions')
    z=hazards_to_curves(p.reshape(-1,h,3))[:,-1,:]
    np.testing.assert_allclose(z.sum(1),1,atol=1e-8)
    return z

def pick(scores):
    return min(scores,key=lambda x:x[0])[1]
