from pathlib import Path
import importlib.util
import pandas as pd
root=Path('reports/freddie-rolling-2026-12-10')
def main():
    path=root/'rolling_study.py'
    assert path.is_file(), 'rolling study protocol not implemented'
    spec=importlib.util.spec_from_file_location('rolling_study',path)
    study=importlib.util.module_from_spec(spec); spec.loader.exec_module(study)
    raw=pd.DataFrame(dict(loan_id=list('abcd'),prediction_date=['2014-01-01','2014-01-01','2014-01-01','2014-05-01'],duration=[3,4,8,7],event=[1,2,2,1],vintage=[2014]*4))
    x=study.windowed(raw,3,'2014-04').set_index('loan_id')
    assert set(x.index)==set('abc')
    assert tuple(x.loc['a',['duration','event']])==(3,1)
    assert tuple(x.loc['b',['duration','event']])==(3,0)
    assert tuple(x.loc['c',['duration','event']])==(3,0)
    y=study.windowed(raw,12,'2014-02').set_index('loan_id')
    assert y.duration.eq(2).all() and y.event.eq(0).all()
    assert study.cohort(raw,2014).loan_id.is_unique
    late=raw.copy(); late.loc[0,'prediction_date']='2015-01-01'
    assert 'a' not in set(study.cohort(late,2014).loan_id)
    c,e=study.partition(raw,42)
    assert set(c.loan_id).isdisjoint(e.loan_id) and len(c)+len(e)==len(raw)
    curves=study.constant_curves(raw,3,7)
    assert curves.shape==(7,3,3) and abs(curves[0,2,1]-.25)<1e-10
    assert (abs(curves.sum(axis=2)-1)<1e-10).all()
    print('PROTOCOL_TESTS_OK')
if __name__=='__main__': main()
