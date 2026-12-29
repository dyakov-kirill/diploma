"""One-parameter prepayment-only tilting with an as-of likelihood."""
import numpy as np
from scipy.optimize import minimize_scalar

def multiplier(p6,d6,delta):
    k=np.exp(delta)
    q=p6/(1-d6)
    return k/(1+(k-1)*q)

def tilt(x,delta):
    x=np.asarray(x,float)
    if delta==0: return x.copy()
    p=x[:,:,2]*multiplier(x[:,-1,2],x[:,-1,1],delta)[:,None]
    y=np.stack([1-x[:,:,1]-p,x[:,:,1],p],axis=2)
    if (y< -1e-12).any() or not np.isfinite(y).all(): raise ValueError('Invalid tilted probabilities')
    return y

def history_slice(entry,duration,event,target,window=9,h=6):
    cutoff=target-2
    i=np.flatnonzero((entry<=cutoff)&(entry>=cutoff-window+1))
    avail=np.minimum(h,cutoff-entry[i]+1)
    return i,np.minimum(duration[i],avail),np.where(duration[i]<=avail,event[i],0)

def population(entry,duration,event,target,mature=False,h=6):
    i,d,e=history_slice(entry,duration,event,target,h=h)
    if mature:
        ok=target-2-entry[i]+1>=h
        i,d,e=i[ok],d[ok],e[ok]
    return i,d,e

def fit_offset(x,t,e,w):
    if len(x)<2000 or np.count_nonzero(e==2)<30: return 0.
    n=np.arange(len(t)); t=t-1; p=x[n,t,2]; f=x[n,t,1]
    p6=x[:,-1,2];d6=x[:,-1,1]
    c=e==0; seen=e==2
    def loss(delta):
        a=multiplier(p6,d6,delta)
        survival=1-f[c]-p[c]*a[c]
        if (survival<=0).any(): return float('inf')
        return float(-np.dot(w[seen],np.log(a[seen]))-np.dot(w[c],np.log(survival))+5*delta*delta)
    cap=float(np.log(2.))
    opt=minimize_scalar(loss,bounds=(-cap,cap),method='bounded',options={'xatol':1e-9})
    if not opt.success: raise ValueError('Offset optimization did not converge')
    return min((float(opt.x),-cap,0.,cap),key=loss)
