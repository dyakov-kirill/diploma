import pickle
from pathlib import Path


class SerializableModel:
    def save(self,path):
        """Local trusted artifacts only; never load untrusted pickle files."""
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        with open(path,'wb') as f: pickle.dump(self,f)

    @classmethod
    def load(cls,path):
        with open(path,'rb') as f: obj=pickle.load(f)
        if not isinstance(obj,cls): raise ValueError('Wrong model type')
        return obj
