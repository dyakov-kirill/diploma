"""Canonical input validation. No source-specific field guesses live here."""
from dataclasses import dataclass
import pandas as pd

FEATURES = ['fico', 'ltv', 'rate', 'loan_age_at_prediction']
REQUIRED = ['loan_id', 'month', 'delinquency', 'zero_balance_code', 'remaining_term',
            'loan_age', 'fico', 'ltv', 'rate', 'origination_date', 'feature_date', 'history_complete']

@dataclass
class ValidationReport:
    rows: int
    loans: int


def validate_histories(frame):
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if frame['loan_id'].isna().any():
        raise ValueError('Missing loan_id')
    months = pd.to_datetime(frame['month'], errors='raise').dt.to_period('M')
    if pd.DataFrame({'loan_id': frame.loan_id, 'month': months}).duplicated().any():
        raise ValueError('duplicate loan-month')
    if months.isna().any():
        raise ValueError('Missing month')
    return ValidationReport(len(frame), frame.loan_id.nunique())


def validate_outcomes(loans):
    import numpy as np
    required = {'loan_id', 'duration', 'event'}
    if not required.issubset(loans):
        raise ValueError('Missing outcome columns')
    if loans.loan_id.duplicated().any():
        raise ValueError('duplicate loan_id')
    d=loans.duration.to_numpy(float); e=loans.event.to_numpy(float)
    if not np.isfinite(d).all() or np.any(d < 1) or np.any(d != np.floor(d)):
        raise ValueError('duration must be positive integer months')
    if not np.isin(e, [0,1,2]).all():
        raise ValueError('event must be 0, 1 or 2')
