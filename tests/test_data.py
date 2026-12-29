import pandas as pd
import pytest
from credit_scenarios.schema import validate_histories
from credit_scenarios.events import build_events
from credit_scenarios.splits import asof, split_ids


def history(status=(0, 0, 3, 0), closure=('', '', '', '01'), months=None):
    n = len(status)
    return pd.DataFrame(dict(loan_id=['a']*n, month=months or list(pd.date_range('2010-01-01', periods=n, freq='MS').strftime('%Y-%m-%d')),
        delinquency=list(status), zero_balance_code=list(closure), remaining_term=[300-i for i in range(n)],
        loan_age=list(range(n)), fico=[700]*n, ltv=[80.]*n, rate=[5.]*n, origination_date=['2009-12-01']*n,
        feature_date=['2010-01-01']*n, history_complete=[True]*n))


def test_duplicate_month_rejected():
    f = history()
    with pytest.raises(ValueError, match='duplicate'):
        validate_histories(pd.concat([f, f.iloc[:1]]))


def test_future_feature_rejected():
    f = history(); f['feature_date'] = '2010-02-01'
    with pytest.raises(ValueError, match='future'):
        build_events(f)


def test_first_event_wins_and_following_rows_do_not_leak():
    result = build_events(history())
    assert result.loans.iloc[0]['event'] == 1
    assert result.loans.iloc[0]['duration'] == 3
    assert result.loans.iloc[0]['fico'] == 700


def test_prepayment_first():
    f=history((0,0,3), ('','01',''))
    row=build_events(f).loans.iloc[0]
    assert (row.event,row.duration)==(2,2)


def test_conflicting_first_event_is_excluded():
    result=build_events(history((0,3), ('','01')))
    assert result.loans.empty
    assert result.audit.iloc[0].reason=='conflicting_events'


def test_censor_gap_before_unknown_period():
    result=build_events(history((0,0,3), ('','',''), ['2010-01-01','2010-02-01','2010-04-01']))
    assert (result.loans.iloc[0].event,result.loans.iloc[0].duration)==(0,2)
    assert result.loans.iloc[0].stop_reason=='gap'


def test_late_entry_unknown_history_excluded_not_backfilled():
    f=history(); f['loan_age']+=10; f['history_complete']=False
    result=build_events(f)
    assert result.loans.empty
    assert result.audit.iloc[0].reason=='unknown_prior_history'


def test_unknown_status_and_other_closure_are_censoring_not_prepayment():
    f=history((0,0,0), ('','09',''))
    row=build_events(f).loans.iloc[0]
    assert (row.event,row.duration,row.stop_reason)==(0,1,'other_closure')
    f=history((0,'XX',3), ('','',''))
    row=build_events(f).loans.iloc[0]
    assert (row.event,row.duration)==(0,1)


def test_asof_masks_future_events_and_removes_unentered_loans():
    loans=build_events(history()).loans
    cut=asof(loans,'2010-02-01')
    assert (cut.iloc[0].event,cut.iloc[0].duration)==(0,2)
    assert asof(loans,'2009-12-01').empty


def test_split_is_deterministic_disjoint_and_complete():
    a,b=split_ids([str(i) for i in range(100)],0.5,17)
    assert set(a).isdisjoint(b)
    assert len(a)+len(b)==100
    assert (a,b)==split_ids([str(i) for i in range(100)],0.5,17)
