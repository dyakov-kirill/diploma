import numpy as np
from .curves import validate_hazards


def negative_log_likelihood(hazards,durations,events):
    h=validate_hazards(hazards); d=np.asarray(durations); e=np.asarray(events)
    if len(d)!=len(h) or len(e)!=len(h) or not len(h):
        raise ValueError('Nonempty aligned outcomes required')
    if np.any(d<1) or np.any(d>h.shape[1]) or np.any(d!=np.floor(d)) or not np.isin(e,[0,1,2]).all():
        raise ValueError('Invalid event or duration')
    logs=np.log(np.clip(h,1e-15,1))
    total=0.
    for i,(t,k) in enumerate(zip(d.astype(int),e.astype(int))):
        total-=logs[i,:t-(k>0),0].sum()
        if k: total-=logs[i,t-1,k]
    return float(total/len(h))
