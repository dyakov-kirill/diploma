import copy
import numpy as np
import torch
from torch import nn
from ..features import FeatureEncoder, person_month, prediction_design
from .base import SerializableModel


class MLPModel(SerializableModel):
    def __init__(self,seed=42,hidden=(64,32),learning_rate=.003,weight_decay=.001):
        self.seed=seed; self.hidden=hidden; self.learning_rate=learning_rate; self.weight_decay=weight_decay

    def fit(self,loans,epochs=100,validation=None,patience=12,batch_size=8192):
        torch.manual_seed(self.seed); torch.set_num_threads(1)
        self.encoder=FeatureEncoder().fit(loans)
        x,y,_,_=person_month(loans,self.encoder)
        x=torch.tensor(x,dtype=torch.float32); y=torch.tensor(y,dtype=torch.long)
        layers=[]; width=x.shape[1]
        for size in self.hidden:
            layers.extend([nn.Linear(width,size),nn.ReLU()]); width=size
        layers.append(nn.Linear(width,3)); self.network=nn.Sequential(*layers)
        optimizer=torch.optim.AdamW(self.network.parameters(),lr=self.learning_rate,weight_decay=self.weight_decay)
        vx=vy=None
        if validation is not None and len(validation):
            va,vb,_,_=person_month(validation,self.encoder)
            vx=torch.tensor(va,dtype=torch.float32); vy=torch.tensor(vb,dtype=torch.long)
        self.training_loss=[]; best=float('inf'); state=None; stale=0
        generator=torch.Generator().manual_seed(self.seed)
        for epoch in range(epochs):
            self.network.train()
            order=torch.randperm(len(x),generator=generator)
            for ix in order.split(batch_size):
                optimizer.zero_grad()
                loss=nn.functional.cross_entropy(self.network(x[ix]),y[ix])
                loss.backward(); optimizer.step()
            self.network.eval()
            with torch.no_grad():
                value=nn.functional.cross_entropy(self.network(x),y,reduction='sum').item()/len(loans)
                score=(nn.functional.cross_entropy(self.network(vx),vy,reduction='sum').item()/len(validation)) if vx is not None else value
            if not np.isfinite(value): raise ValueError('Non-finite training loss')
            self.training_loss.append(value)
            if score<best-1e-6:
                best=score; state=copy.deepcopy(self.network.state_dict()); stale=0
            else: stale+=1
            if vx is not None and stale>=patience: break
        self.network.load_state_dict(state); self.network.eval()
        self.max_month=int(loans.duration.max())
        return self

    def predict_hazards(self,loans,months=36):
        if loans.empty: return np.empty((0,months,3))
        x=prediction_design(loans,self.encoder,months)
        self.network.eval()
        with torch.no_grad():
            result=torch.cat([self.network(t).softmax(1) for t in torch.tensor(x,dtype=torch.float32).split(8192)]).numpy()
        return result.reshape(len(loans),months,3)

    def finetune(self,loans,epochs=30,output_only=True):
        """Return independent updated model; preprocessing is frozen."""
        result=copy.deepcopy(self)
        torch.manual_seed(self.seed)
        for p in result.network.parameters(): p.requires_grad=not output_only
        for p in result.network[-1].parameters(): p.requires_grad=True
        x,y,_,_=person_month(loans,result.encoder)
        x=torch.tensor(x,dtype=torch.float32); y=torch.tensor(y,dtype=torch.long)
        optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad,result.network.parameters()),lr=self.learning_rate/10,weight_decay=self.weight_decay)
        result.network.train()
        for _ in range(epochs):
            optimizer.zero_grad(); loss=nn.functional.cross_entropy(result.network(x),y)
            loss.backward(); optimizer.step()
        result.network.eval()
        return result
