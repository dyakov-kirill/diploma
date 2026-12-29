import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from ..features import FeatureEncoder, person_month, prediction_design
from .base import SerializableModel


class BaselineModel(SerializableModel):
    def __init__(self,seed=42,regularization=.01):
        self.seed=seed; self.regularization=regularization

    def fit(self,loans,epochs=200,validation=None):
        self.encoder=FeatureEncoder().fit(loans)
        x,y,_,_=person_month(loans,self.encoder); x=np.column_stack([np.ones(len(x)),x])
        n=len(loans); width=x.shape[1]
        def objective(flat):
            w=flat.reshape(width,2); logits=np.column_stack([np.zeros(len(x)),x@w])
            loss=np.sum(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y])/n
            p=softmax(logits,axis=1); p[np.arange(len(y)),y]-=1
            grad=x.T@p[:,1:]/n+2*self.regularization*w
            return loss+self.regularization*np.sum(w*w),grad.ravel()
        zero=np.zeros(width*2); self.training_loss=[float(objective(zero)[0])]
        result=minimize(objective,zero,jac=True,method='L-BFGS-B',options={'maxiter':epochs})
        if not np.isfinite(result.fun): raise ValueError('Non-finite training objective')
        self.coef=result.x.reshape(width,2)
        self.training_loss.append(float(result.fun)); self.optimization_status=str(result.message)
        self.max_month=int(loans.duration.max())
        return self

    def predict_hazards(self,loans,months=36):
        if loans.empty: return np.empty((0,months,3))
        x=prediction_design(loans,self.encoder,months); x=np.column_stack([np.ones(len(x)),x])
        p=softmax(np.column_stack([np.zeros(len(x)),x@self.coef]),axis=1)
        return p.reshape(len(loans),months,3)
