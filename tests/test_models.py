import numpy as np
import pandas as pd
import pytest
from credit_scenarios.models.baseline import BaselineModel
from credit_scenarios.models.mlp import MLPModel
from credit_scenarios.adaptation import fit_adapter


def loans(n=90):
    return pd.DataFrame(dict(loan_id=[str(i) for i in range(n)],fico=np.tile([580.,720.,800.],n//3),
        ltv=np.tile([95.,70.,50.],n//3),rate=[5.]*n,loan_age_at_prediction=[0]*n,
        duration=np.tile([2,4,6],n//3),event=np.tile([1,2,0],n//3)))


@pytest.mark.parametrize('cls',[BaselineModel,MLPModel])
def test_model_learns_and_roundtrips(cls,tmp_path):
    f=loans(); model=cls(seed=7)
    model.fit(f,epochs=80)
    h=model.predict_hazards(f,6)
    assert h.shape==(len(f),6,3)
    np.testing.assert_allclose(h.sum(2),1,atol=1e-6)
    assert np.isfinite(h).all()
    assert model.training_loss[-1]<model.training_loss[0]
    path=tmp_path/'model.pkl'; model.save(path)
    loaded=cls.load(path)
    np.testing.assert_allclose(h,loaded.predict_hazards(f,6),atol=1e-7)
    f.loc[0,'fico']=np.nan
    assert np.isfinite(loaded.predict_hazards(f.iloc[:1],6)).all()


def test_adapter_identity_and_rare_events_stay_finite():
    f=loans(); model=BaselineModel().fit(f)
    before=model.predict_hazards(f,6)
    empty=fit_adapter(model,f.iloc[:0])
    np.testing.assert_allclose(empty.transform(before),before)
    zero=f.copy(); zero['event']=0
    adapter=fit_adapter(model,zero,adaptive=True)
    adjusted=adapter.transform(before)
    assert np.isfinite(adjusted).all()
    np.testing.assert_allclose(adjusted.sum(2),1,atol=1e-6)
    np.testing.assert_allclose(model.predict_hazards(f,6),before)
