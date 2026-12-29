"""Origination-only product attributes for Freddie Mac sample extracts."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from credit_scenarios.features import FeatureEncoder

CATS=('P','C','N','R','9')
WIDTH=9 # five purpose indicators, two numerical attributes, two missing flags

def decode(stream,width):
    if width not in (31,32): raise ValueError('Unknown origination schema')
    rows=[]
    for line in stream:
        fields=line.rstrip(b'\r\n').split(b'|')
        if len(fields)!=width: raise ValueError('Inconsistent origination field count')
        rows.append(tuple(fields[i].strip().decode('ascii') for i in [19,9,20,21]))
    f=pd.DataFrame(rows,columns=['loan_id','dti','purpose','term'])
    if f.empty or f.loan_id.eq('').any() or not f.loan_id.is_unique: raise ValueError('Bad or duplicate origination key')
    f['purpose']=f.purpose.replace('','9')
    if not f.purpose.isin(CATS).all(): raise ValueError('Unknown loan purpose code')
    f['dti']=pd.to_numeric(f.dti.replace({'':'','999':''}),errors='raise')
    f['term']=pd.to_numeric(f.term.replace({'':'','999':''}),errors='raise')
    if not (f.dti.dropna().between(0,65).all() and f.term.dropna().between(1,600).all()):
        raise ValueError('Out-of-range origination DTI or term')
    return f

def enjoin(loans,orig):
    f=loans.merge(orig,on='loan_id',validate='one_to_one',how='left',sort=False,indicator=True)
    if not f._merge.eq('both').all(): raise ValueError('Outcome row is missing origination attributes')
    return f.drop(columns='_merge')

def enrich(f,year,width):
    path=__import__('pathlib').Path.home()/'Downloads'/f'sample_{year}.zip'
    with ZipFile(path) as z, z.open(f'sample_orig_{year}.txt') as stream:
        return enjoin(f,decode(stream,width))

class ProductEncoder(FeatureEncoder):
    def fit(self,loans):
        super().fit(loans)
        a=loans[['dti','term']].to_numpy(dtype=float)
        self.med=np.nanmedian(a,axis=0)
        b=np.where(np.isnan(a),self.med,a)
        self.mean=b.mean(axis=0);self.std=b.std(axis=0)
        if not np.isfinite(self.std).all() or (self.std==0).any(): raise ValueError('No variation in numeric product feature')
        return self

    def transform(self,loans):
        base=super().transform(loans)
        a=loans[['dti','term']].to_numpy(dtype=float)
        missing=np.isnan(a)
        a=(np.where(missing,self.med,a)-self.mean)/self.std
        cat=loans.purpose.to_numpy()[:,None]==np.array(CATS)[None,:]
        if not np.all(cat.sum(axis=1)==1): raise ValueError('Invalid purpose')
        return np.column_stack((base,a,missing,cat))
