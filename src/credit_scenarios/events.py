"""Construct first-event outcomes from uninterrupted observed monthly histories."""
from dataclasses import dataclass
import pandas as pd
from .schema import validate_histories

@dataclass
class EventTable:
    loans: pd.DataFrame
    audit: pd.DataFrame


def build_events(history, rules=None):
    validate_histories(history)
    f=history.copy()
    for key in ['month','feature_date','origination_date']:
        f[key]=pd.to_datetime(f[key], errors='raise')
    f['month']=f.month.dt.to_period('M').dt.to_timestamp()
    rows=[]; audit=[]
    for loan_id,g in f.groupby('loan_id',sort=True):
        g=g.sort_values('month'); first=g.iloc[0]
        if first.feature_date > first.month:
            raise ValueError(f'future feature for {loan_id}')
        if not (first.history_complete == True):
            audit.append(dict(loan_id=loan_id,reason='unknown_prior_history')); continue
        if pd.isna(first.remaining_term) or first.remaining_term<=36:
            audit.append(dict(loan_id=loan_id,reason='short_remaining_term')); continue
        event=0; duration=0; reason='administrative'; excluded=False
        prev=None
        for row in g.itertuples():
            month=row.month.to_period('M')
            if prev is not None and month.ordinal != prev.ordinal+1:
                reason='gap'; break
            delinquency=pd.to_numeric(row.delinquency,errors='coerce')
            # RA/unknown servicing status cannot establish event-free follow-up.
            if pd.isna(delinquency) or delinquency<0:
                reason='unknown_status'; break
            code=str(row.zero_balance_code).strip()
            if code in ('nan','None','0','00'): code=''
            code=code.zfill(2) if code else ''
            default=delinquency>=3
            prepay=code=='01' and row.remaining_term>0
            if default and prepay:
                audit.append(dict(loan_id=loan_id,reason='conflicting_events')); excluded=True; break
            if code and not (prepay or default):
                reason='maturity' if code=='01' else 'other_closure'; break
            duration+=1
            if default or prepay:
                event=1 if default else 2; reason='event'; break
            prev=month
        if excluded: continue
        if duration==0:
            audit.append(dict(loan_id=loan_id,reason='no_complete_observation')); continue
        rows.append(dict(loan_id=str(loan_id),prediction_date=first.month,cohort=str(first.origination_date.to_period('Q')),
            origination_date=first.origination_date,loan_age_at_prediction=float(first.loan_age),
            fico=first.fico,ltv=first.ltv,rate=first.rate,duration=duration,event=event,stop_reason=reason))
    columns=['loan_id','prediction_date','cohort','origination_date','loan_age_at_prediction','fico','ltv','rate','duration','event','stop_reason']
    return EventTable(pd.DataFrame(rows,columns=columns),pd.DataFrame(audit,columns=['loan_id','reason']))
