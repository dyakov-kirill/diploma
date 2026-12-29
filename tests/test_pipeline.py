import numpy as np
import pandas as pd
from credit_scenarios.synthetic import generate_loans
from credit_scenarios.experiment import run_experiment
from credit_scenarios.predict import predict_scenarios
from credit_scenarios.models.baseline import BaselineModel


def test_generator_reproducible_and_cohorts_are_disjoint():
    a=generate_loans(n_per_cohort=30,seed=12)
    b=generate_loans(n_per_cohort=30,seed=12)
    pd.testing.assert_frame_equal(a,b)
    assert a.loan_id.is_unique
    assert set(a.event)<=set([0,1,2])
    assert a.duration.between(1,36).all()


def test_hidden_future_does_not_change_fitted_predictions(tmp_path):
    a=generate_loans(n_per_cohort=50,seed=3)
    b=a.copy()
    mask=(b.cohort=='2014Q1') & (b.duration>6)
    b.loc[mask,'event']=1; b.loc[mask,'duration']=7
    cfg=dict(seed=5,epochs=8,windows=[6],horizons=[12,24,36],bootstrap=10,models=['baseline'],target_cohorts=['2014Q1'])
    r1=run_experiment(a,tmp_path/'a',cfg)
    r2=run_experiment(b,tmp_path/'b',cfg)
    np.testing.assert_allclose(r1['predictions'],r2['predictions'])
    assert (tmp_path/'a'/'metrics.csv').is_file()
    assert set(r1['metrics'].method)=={'baseline','baseline_fixed','baseline_adaptive'}


def test_predict_probabilities_and_domain_status():
    f=generate_loans(n_per_cohort=20,seed=6)
    model=BaselineModel().fit(f)
    x=f.iloc[:2].copy(); x.loc[x.index[0],'fico']=1200
    result=predict_scenarios(model,x,[12,24,36])
    assert len(result)==6
    np.testing.assert_allclose(result[['survival','default','prepayment']].sum(axis=1),1)
    assert result.iloc[0].status=='outside_training_range'
