import numpy as np
import pytest
from credit_scenarios.models.curves import hazards_to_curves
from credit_scenarios.models.likelihood import negative_log_likelihood
from credit_scenarios.metrics import CensoringKM, brier_score, cumulative_auc, calibration_table


def test_hand_computed_curves():
    h=np.tile([.8,.1,.1],(2,2,1))
    c=hazards_to_curves(h)
    np.testing.assert_allclose(c[0,1],[.64,.18,.18])
    np.testing.assert_allclose(c.sum(axis=2),1)
    assert np.all(np.diff(c[:,:,1:],axis=1)>=0)


def test_bad_hazards_rejected():
    with pytest.raises(ValueError):
        hazards_to_curves(np.array([[[.8,.2,.2]]]))


def test_event_and_censor_likelihood_by_hand():
    h=np.tile([.8,.1,.1],(3,3,1))
    # default at 1, prepayment at 2, censored after 3 complete months
    expected=-(np.log(.1)+np.log(.8*.1)+np.log(.8**3))/3
    assert negative_log_likelihood(h,[1,2,3],[1,2,0])==pytest.approx(expected)


def test_fully_observed_brier_and_competing_controls():
    # At t=2: default, competing event, still followed past 2, respectively
    d=np.array([1,1,3]); e=np.array([1,2,0]); p=np.array([.8,.3,.2])
    km=CensoringKM.fit(d,e)
    assert brier_score(p,d,e,2,1,km)==pytest.approx((.04+.09+.04)/3)
    assert cumulative_auc(p,d,e,2,1,km)==1


def test_ipcw_censoring_weights_by_hand():
    # first subject censored at 1; G(2)=2/3. Two observed outcomes each weight 1.5
    d=np.array([1,2,3]); e=np.array([0,1,0]); p=np.array([.5,.8,.2])
    km=CensoringKM.fit(d,e)
    assert brier_score(p,d,e,2,1,km)==pytest.approx(.04)


def test_unsupported_horizon_and_auc_are_nan():
    km=CensoringKM.fit([1,2],[0,0])
    assert np.isnan(brier_score([.1,.2],[1,2],[0,0],36,1,km))
    assert np.isnan(cumulative_auc([.1,.2],[1,2],[0,0],1,1,km))


def test_calibration_uses_competing_incidence():
    table=calibration_table([.2,.2,.2,.2],[1,1,3,3],[1,2,0,0],2,1,bins=1)
    assert table.iloc[0].observed==pytest.approx(.25)
